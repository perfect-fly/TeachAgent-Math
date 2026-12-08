"""Replay the original mixed-answer cases with the current explanation behavior."""

import argparse
import sys
from pathlib import Path

from eval_stepwise_teaching import compare
from eval_teaching_knowledge import SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, write_json


EVAL = ROOT / "data" / "eval"
OUT = EVAL / "partial_explanations"
RESULTS = OUT / "responses.json"
BENCHMARKS = {"CT-06": "step_citations", "RH-09": "refusal_hallucination", "CT-03": "step_citations"}
TEACHING_FILE = "src/rag/teaching.py"


def load_cases():
    cases, previous, origin = [], {}, {}
    settings = {}
    for case_id, name in BENCHMARKS.items():
        source_dir = EVAL / name
        before_path = source_dir / "responses.json"
        cases_path = source_dir / "cases.json"
        suite = read_json(cases_path)
        recorded = read_json(before_path)
        settings[name] = recorded["settings"]
        if digest(cases_path.read_bytes()) != settings[name]["cases_sha256"]:
            raise ValueError(f"The original {name} case manifest changed.")
        original = next(c for c in suite["cases"] if c["id"] == case_id)
        previous[case_id], = recorded["items"][case_id]["arms"]["current"][:1]
        request = "\n\n".join(filter(None, (original["problem"], suite.get("prompt_suffix", ""))))
        if request != previous[case_id]["query"]:
            raise ValueError(f"Original user request differs for {case_id}.")
        origin[case_id] = {
            "suite": name, "source_cases_sha256": settings[name]["cases_sha256"],
            "old_responses_sha256": digest(before_path.read_bytes()),
        }
        cases.append({
            "id": case_id, "problem": request, "mode": "explain",
            "turns": [{"query": "", "level": previous[case_id]["level_requested"]}],
        })
    return cases, previous, origin, settings


def main(audit_only, output_dir):
    cases, previous, origin, benchmarks = load_cases()
    if audit_only:
        print("Checked all three original student requests.")
        return

    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, DEEPSEEK_API_KEY, DEEPSEEK_MODEL, EMBEDDING_PRECISION, TOP_K

    raw, base = load_corpus()
    additions, refs, _ = load_knowledge(len(base))
    knowledge = read_json(EVAL / "teaching_knowledge" / "knowledge_manifest.json")
    if digest(raw) != knowledge["base_corpus_sha256"] or refs != knowledge["added"]:
        raise ValueError("The corpus or supplements differ from the earlier evaluations.")
    index = {"corpus_sha256": knowledge["corpus_sha256"], "embedding_precision": EMBEDDING_PRECISION}
    if (not DEEPSEEK_API_KEY or CHROMA_DIR.name != SUPPLEMENTED_INDEX
            or read_json(CHROMA_DIR / "evaluation_manifest.json") != index):
        raise ValueError("Configure the same supplemented index and DeepSeek credentials as before.")

    settings = {
        **index, "origin": origin, "retrieval": "hybrid", "model_requested": DEEPSEEK_MODEL,
        "temperature": 0.3, "sympy": False, "page_sha256": digest((ROOT / "app/index.html").read_bytes()),
    }
    for benchmark in benchmarks.values():
        if (DEEPSEEK_MODEL, EMBEDDING_PRECISION, TOP_K, settings["temperature"], index["corpus_sha256"]) != (
            benchmark["model_requested"], benchmark["embedding_precision"], benchmark["v1_global_top_k"],
            benchmark["temperature"], benchmark["index_sha256"]["current"],
        ):
            raise ValueError("The model, temperature, or index configuration differs from the original run.")
        source_hashes = {file: digest((ROOT / file).read_bytes()) for file in benchmark["source_sha256"]}
        if any(source_hashes[file] != old for file, old in benchmark["source_sha256"].items() if file != TEACHING_FILE):
            raise ValueError("Production files outside the teaching format differ from the original run.")
        settings["source_sha256"] = source_hashes

    output_dir.mkdir(parents=True, exist_ok=True)
    run = compare(cases, base + additions, settings, variants=("stepwise",), result_path=output_dir / RESULTS.name)
    before_models = {r["model"] for row in previous.values() for r in row["completions"]}
    if set(run["model_returned"]) != before_models:
        raise ValueError("The rerun used a different model than the original benchmark.")

    comparison = {}
    for case in cases:
        case_id = case["id"]
        before = previous[case_id]
        after, = run["items"][case_id]["stepwise"]
        if (after["query"] != before["query"]
                or after["retrieved_evidence_ids"] != [c["id"] for c in before["retrieved"]]):
            raise ValueError(f"The query or retrieved candidate order changed for {case_id}.")
        comparison[case_id] = {
            "before_status": before["status"], "before_steps": before.get("steps", []),
            "before_next_question": before.get("next_question", ""), "before_answer": before.get("answer", ""),
            "before_error": before.get("error"), "after_answer": after["answer"], "after_steps": after["steps"],
            "after_next_question": after["next_question"], "after_citations": after["citations"],
            "format_attempts": after["format_attempts"],
        }
    write_json(output_dir / "comparison.json", {"settings": settings, "cases": comparison})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.audit_only, args.output_dir)
