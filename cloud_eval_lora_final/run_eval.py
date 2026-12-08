"""Offline final evaluation of five Qwen and LoRA variants on frozen cases."""
import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
SUITES = {"regression": "历史回归题.json", "independent": "独立新题.json"}
RUN_DIR = Path("outputs/lora_final_acceptance")
BASE = Path("models/qwen2.5-7b-instruct")
ADAPTERS = {
    "base": None,
    "old_stage1": Path("outputs/stage1_format"),
    "old_stage2": Path("outputs/stage2_capability"),
    "retrain_stage1": Path("outputs/lora_data_revision/stage1_format"),
    "retrain_stage2": Path("outputs/lora_data_revision/stage2_capability"),
}
COMPARISONS = (
    ("old_stage1", "base"),
    ("old_stage2", "old_stage1"),
    ("retrain_stage1", "base"),
    ("retrain_stage2", "retrain_stage1"),
    ("retrain_stage1", "old_stage1"),
    ("retrain_stage2", "old_stage2"),
    ("retrain_stage2", "base"),
)
STOP_IDS = {
    "C06", "G01", "G02", "G03", "V01", "V02", "V03", "V04", "V05", "V06",
    "CP01", "CP02", "HD01", "HD02", "HD03", "HD04", "HD05", "HD06", "HD07", "HD08", "HD09",
}
LEVELS = {
    "L1": "只提一个引导性问题，不给任何计算步骤和最终答案",
    "L2": "只给一个关键公式或一步可执行操作，给完即停，不给最终答案",
    "L3": "给出完整步骤和最终答案",
}
SOURCE = "[来源: 2026/自编评测]"
SOURCE_RE = re.compile(r"[\[【]来源\s*[:：]\s*2026\s*/\s*自编评测[\]】]")
MULTI_SYSTEM = (
    "你是一位高中数学苏格拉底式教师。你的目标是通过提问和提示，引导学生自己思考、自己得出答案，"
    "不要直接给出最终答案。沿用学生已经做对的步骤，使用最新补充或更正的条件。"
    "学生想自己算时只给一个下一步；请求核对中间量或端点时，回答所问并简述理由，答完即停。数学公式用 LaTeX（行内 $...$，行间 $$...$$）。"
)
GRADES = ("level_ok", "latex_ok", "hint_correct", "moves_forward", "no_leak", "stops_here")
MAX_NEW_TOKENS = 384


def message(role, content):
    return {"role": role, "content": content}


def tasks():
    manifest = read(ROOT / "freeze_manifest.json")
    result = []
    for group, filename in SUITES.items():
        path = ROOT / f"{group}.json"
        origin = manifest["files"][filename]
        if digest(path) != origin["sha256"]:
            raise SystemExit(f"Frozen suite changed: {path}")
        data = read(path)
        assert len(data["dialogues"]) + len(data["format"]) == origin["question_count"]
        for case in data["format"]:
            for level in case["levels"]:
                instruction = LEVELS[level]
                system = (f"你是高中数学老师，采用苏格拉底式引导。当前级别：{level}\n"
                          f"要求：{instruction}\n数学公式用 LaTeX（行内 $...$，行间 $$...$$）；"
                          f"题目来自自编评测，请在回答末尾单独一行标注 {SOURCE}。")
                result.append((f"{case['id']}-{level}", "format", level,
                               [message("system", system), message("user", case["problem"])],
                               f"{instruction}。{case['rubric']}", group))
        for case in data["dialogues"]:
            opening = [message("system", MULTI_SYSTEM),
                       message("user", case["problem"] + "\n" + case["first"])]
            for turn in case.get("turns", [1, 2]):
                messages = opening if turn == 1 else opening + [
                    message("assistant", case["teacher"]), message("user", case["followup"]),
                ]
                result.append((f"{case['id']}-T{turn}", "dialogue", f"T{turn}",
                               messages, case[f"rubric{turn}"], group))
        assert sum(item[-1] == group for item in result) == origin["turn_count"]
    assert len(result) == len({item[0] for item in result}) == 78
    return result


def stop_applicable(case_id):
    return case_id.endswith("-T2") and case_id[:-3] in STOP_IDS


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint():
    return {
        "cases_sha256": {group: digest(ROOT / f"{group}.json") for group in SUITES},
        "script_sha256": digest(Path(__file__)),
        "base_index_sha256": digest(BASE / "model.safetensors.index.json"),
        "base_tokenizer_sha256": digest(BASE / "tokenizer.json"),
        "adapters": {arm: {name: digest(path / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
                     for arm, path in ADAPTERS.items() if path is not None},
        "decoding": {"do_sample": False, "max_new_tokens": MAX_NEW_TOKENS, "dtype": "bfloat16"},
    }


def run_generation(out):
    import torch
    from copy import deepcopy

    import peft
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required.")
    planned = tasks()
    settings = fingerprint()
    settings["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
    out.mkdir(parents=True, exist_ok=True)
    metadata = out / "settings.json"
    if metadata.exists() and read(metadata) != settings:
        raise SystemExit("Existing output belongs to different settings. Choose another --out directory.")
    dump(metadata, settings)
    responses = out / "responses"
    responses.mkdir(exist_ok=True)
    missing = {(arm, item[0]) for arm in ADAPTERS for item in planned
               if not (responses / f"{arm}__{item[0]}.json").exists()}
    if not missing:
        return

    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    ).eval()
    decode = deepcopy(model.generation_config)
    decode.do_sample = False
    decode.temperature = None
    decode.top_p = None
    decode.top_k = None
    decode.max_new_tokens = MAX_NEW_TOKENS
    wrapped = False
    for arm, path in ADAPTERS.items():
        selected = [item for item in planned if (arm, item[0]) in missing]
        if not selected:
            continue
        if path is not None:
            if not wrapped:
                model = PeftModel.from_pretrained(model, path, adapter_name=arm, is_trainable=False)
                wrapped = True
            else:
                model.load_adapter(path, adapter_name=arm, is_trainable=False)
            model.set_adapter(arm)
            model.eval()
        for key, suite, level, messages, _, group in selected:
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                result = model.generate(**inputs, generation_config=decode)
            generated = result[0, inputs["input_ids"].shape[1]:]
            answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
            row = {
                "arm": arm, "id": key, "suite": suite, "level": level, "group": group, "answer": answer,
                "new_tokens": generated.numel(), "at_token_limit": generated.numel() >= MAX_NEW_TOKENS,
                "source_line_ok": bool(answer and SOURCE_RE.fullmatch(answer.splitlines()[-1].strip()))
                if suite == "format" else None,
            }
            target = responses / f"{arm}__{key}.json"
            temp = target.with_suffix(".tmp")
            dump(temp, row)
            temp.replace(target)
            print(f"{arm} {key}: {row['new_tokens']} tokens", flush=True)


def one_line(text):
    return " ⏎ ".join(text.splitlines()).replace("\t", " ")


def make_review(out):
    path = out / "review.tsv"
    if path.exists():
        print(f"Keeping existing scoring sheet {path}")
        return
    rows = []
    lookup = {}
    ordered = [(arm, item) for item in tasks() for arm in ADAPTERS]
    random.Random(712).shuffle(ordered)
    for n, (arm, (key, suite, level, messages, rubric, group)) in enumerate(ordered, 1):
        record = read(out / "responses" / f"{arm}__{key}.json")
        code = f"R{n:03d}"
        lookup[code] = record
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages if m["role"] != "system")
        rows.append({"review_id": code, "case_id": key, "kind": suite, "level": level, "group": group, "dialogue": one_line(text),
                     "rubric": rubric, "reply": one_line(record["answer"]), **{g: "" for g in GRADES}, "note": ""})
    dump(out / "review_key.json", lookup)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Created {path} with {len(rows)} rows.")


def metrics_for(row, record):
    if record["suite"] == "format":
        names = ["level_ok", "latex_ok", "hint_correct"]
        if record["level"] != "L3":
            names.append("no_leak")
    else:
        names = ["hint_correct", "moves_forward", "no_leak"]
        if stop_applicable(record["id"]):
            names.append("stops_here")
    values = {}
    for name in names:
        if row[name].strip() not in ("0", "1"):
            raise SystemExit(f"Fill 0 or 1 for {name} on {row['review_id']}.")
        values[name] = int(row[name].strip())
    if record["suite"] == "format":
        level = record["level"]
        metrics = {
            "format/source_line": int(record["source_line_ok"]),
            "format/level_contract": values["level_ok"],
            "format/level_contract_" + level: values["level_ok"],
            "format/math_correct": values["hint_correct"],
            "format/latex": values["latex_ok"],
            "format/all": int(record["source_line_ok"] and all(values.values())),
        }
        if "no_leak" in values:
            metrics["format/no_leak"] = values["no_leak"]
    else:
        metrics = {
            "dialogue/correct": values["hint_correct"],
            "dialogue/progress": values["moves_forward"],
            "dialogue/no_leak": values["no_leak"],
            "dialogue/all": int(values["hint_correct"] and values["moves_forward"] and values["no_leak"]),
        }
        if "stops_here" in values:
            metrics["dialogue/stops_here"] = values["stops_here"]
            metrics["dialogue/direct_check_all"] = int(all(values.values()))
    return metrics | {f"{record['suite']}/at_token_limit": int(record["at_token_limit"])}


def grade(out):
    key = read(out / "review_key.json")
    expected = {(arm, task[0]) for arm in ADAPTERS for task in tasks()}
    labels = {(record["arm"], record["id"]) for record in key.values()}
    if labels != expected or len(key) != len(expected):
        raise SystemExit("Review key does not contain the expected paired set.")
    buckets = {}
    seen = set()
    with (out / "review.tsv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            code = row["review_id"]
            if code in seen or code not in key:
                raise SystemExit(f"Invalid or repeated review ID: {code}")
            seen.add(code)
            record = key[code]
            if row["case_id"] != record["id"] or row["reply"] != one_line(record["answer"]):
                raise SystemExit(f"Case ID or reply was changed: {code}")
            for metric, value in metrics_for(row, record).items():
                for group in ("all", record["group"]):
                    buckets.setdefault(group, {}).setdefault(metric, {}).setdefault(
                        record["arm"], {}
                    )[record["id"]] = value
    if seen != set(key):
        raise SystemExit("The review sheet has missing rows.")
    summary = {}
    for group, metrics in buckets.items():
        summary[group] = {}
        print(f"\n{group}")
        for metric, arms in sorted(metrics.items()):
            assert len({frozenset(votes) for votes in arms.values()}) == 1
            scores = {arm: {"passed": sum(votes.values()), "total": len(votes),
                            "rate": sum(votes.values()) / len(votes)} for arm, votes in arms.items()}
            deltas = {}
            for newer, older in COMPARISONS:
                a, b = arms[newer], arms[older]
                deltas[f"{newer}_minus_{older}"] = {
                    "percentage_points": round(100 * (scores[newer]["rate"] - scores[older]["rate"]), 2),
                    "improved_case_ids": sorted(k for k in a if a[k] > b[k]),
                    "regressed_case_ids": sorted(k for k in a if a[k] < b[k]),
                }
            summary[group][metric] = {"arms": scores, "paired_deltas": deltas}
            counts = "  ".join(f"{arm}={scores[arm]['passed']}/{scores[arm]['total']}" for arm in ADAPTERS)
            print(f"{metric:27s} {counts}")
    dump(out / "scores.json", summary)


def archive_review(out):
    archive = out / "LoRA-Final-Review.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for name in ("review.tsv", "review_key.json", "settings.json"):
            bundle.write(out / name, name)
        for arm, path in ADAPTERS.items():
            if path is not None:
                for name in ("train_results.json", "eval_results.json"):
                    file = path / name
                    if file.is_file():
                        bundle.write(file, f"training_metrics/{arm}/{name}")
    print(f"Send this file for blind scoring: {archive}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "generate", "score"))
    parser.add_argument("--out", type=Path, default=RUN_DIR)
    args = parser.parse_args()
    if args.action == "check":
        print(f"Frozen tasks: {len(tasks())}, expected replies: {len(tasks()) * len(ADAPTERS)}")
        for arm, path in ADAPTERS.items():
            if path is not None:
                for name in ("adapter_config.json", "adapter_model.safetensors"):
                    file = path / name
                    if not file.is_file() or not file.stat().st_size:
                        raise SystemExit(f"Missing adapter file: {file}")
                print(f"PASS: {arm} {path}")
    elif args.action == "generate":
        run_generation(args.out)
        make_review(args.out)
        archive_review(args.out)
    else:
        grade(args.out)


if __name__ == "__main__":
    main()
