"""Run the v1 and current teaching paths on frozen regression and fresh cases."""

import argparse
import logging
import math
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from eval_ablation import verify_index
from eval_stepwise_teaching import CASES as STEPWISE_CASES
from eval_teaching_knowledge import ORIGINAL_INDEX, OUT as KNOWLEDGE_RUN
from eval_teaching_knowledge import SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, write_json

OUT = ROOT / "data" / "eval" / "acceptance"
CASES = OUT / "cases.json"
RESULTS = OUT / "responses.json"
CLARIFICATION_FOLLOWUPS = ROOT / "data" / "eval" / "clarification" / "followups.json"
ARMS = ("v1", "current")


def load_cases():
    suite = read_json(CASES)
    source = {case["id"]: case for case in read_json(STEPWISE_CASES)["cases"]}
    regressions = []
    for spec in suite["regressions"]:
        original = source[spec["source"]]
        turns = original["turns"] + ([spec["clarification"]] if "clarification" in spec else [])
        regressions.append({**original, **spec, "category": "regression", "turns": turns})
    cases = regressions + suite["fresh"]
    if len(cases) != len({row["id"] for row in cases}):
        raise ValueError("Acceptance case IDs must be unique.")
    return cases


def audit_new_questions(cases, base, examples, output_dir=OUT):
    previous = []
    for path in (
        "independent_v1_1/questions.json", "independent_retrieval/queries.json", "retrieval_followup/development.json",
        "teaching_retrieval/queries.json", "stepwise_teaching/cases.json",
    ):
        data = read_json(ROOT / "data" / "eval" / path)
        for item in data.get("items", data.get("cases")):
            stem = item.get("stem") or item.get("query") or item["problem"]
            previous.append({"type": "question", "question": stem, "id": item["id"], "source": path})
    knowledge_cases = [{"type": "question", "question": ex["stem"], "id": ex["id"], "source": "knowledge/example"}
                       for ex in examples]
    fresh = [{"id": case["id"], "stem": case["problem"]} for case in cases if case["category"] != "regression"]
    matches = nearest_matches(fresh, base + knowledge_cases + previous)
    write_json(output_dir / "overlap_audit.json", {"cases_sha256": digest(CASES.read_bytes()), "items": matches})
    if not all(row["accepted"] for row in matches):
        raise ValueError("A fresh question overlaps the corpus or a used evaluation case.")


def latency_summary(state, *, arms=ARMS):
    groups = {}
    for group in ("all", "fresh", "regression", "hard", "missing"):
        groups[group] = {}
        for arm in arms:
            rows = [row for item in state["items"].values() for row in item["arms"][arm]
                    if group == "all" or item["category"] == group or (group == "fresh" and item["category"] != "regression")]
            valid = [row for row in rows if row["status"] == "ok"]
            totals = sorted(row["elapsed_ms"] for row in valid)
            groups[group][arm] = {
                "ok": len(valid), "errors": len(rows) - len(valid),
                "recorded_failed_requests": len(rows) - len(valid) + sum(len(row.get("failed_attempts", [])) for row in rows),
                "median_ms": round(median(totals), 2) if totals else None,
                "p90_ms": totals[math.ceil(.9 * len(totals)) - 1] if totals else None,
                "median_retrieval_ms": round(median(row["retrieval_ms"] for row in valid), 2) if valid else None,
                "median_completion_ms": round(median(sum(c["elapsed_ms"] for c in row["completions"]) for row in valid), 2) if valid else None,
            }
    return groups


def compare(cases, base, additions, settings, index_path, output_dir=OUT, *, inspect_messages=None,
            allow_response_errors=False, arms=ARMS, record_completion_text=False):
    import chromadb
    from fastapi.testclient import TestClient

    from config import COLLECTION_NAME
    from src.api import main as api

    state = {"settings": settings, "items": {}}
    results = output_dir / "responses.json"
    if results.exists():
        state = read_json(results)
        if settings != state["settings"]:
            raise ValueError("The result file belongs to a different benchmark or implementation.")
    logging.getLogger("src.rag.generator").setLevel(logging.CRITICAL)

    with TestClient(api.app) as client:
        collections = {}
        if "v1" in arms:
            old_client = chromadb.PersistentClient(path=str(index_path.with_name(ORIGINAL_INDEX)))
            collections["v1"] = old_client.get_collection(COLLECTION_NAME)
            verify_index(collections["v1"], base)
        if "current" in arms:
            collections["current"] = api.retriever.col
            verify_index(collections["current"], base + additions)
        api.generator.sympy_tool = None
        original_search = api.retriever.search
        completion_api = api.generator.client.chat.completions
        create = completion_api.create
        trace = {}

        def tracked_search(*args, **kwargs):
            start = perf_counter()
            chunks = original_search(*args, **kwargs)
            trace["retrieval_ms"] += (perf_counter() - start) * 1000
            trace["retrieved"] = [{key: chunk.get(key) for key in ("id", "source", "year", "exam")} for chunk in chunks]
            return chunks

        def tracked_completion(**kwargs):
            start = perf_counter()
            response = create(**kwargs)
            row = {"elapsed_ms": round((perf_counter() - start) * 1000, 2), "model": response.model}
            if response.usage:
                row.update(prompt_tokens=response.usage.prompt_tokens, completion_tokens=response.usage.completion_tokens)
            if record_completion_text:
                row["response_text"] = response.choices[0].message.content if response.choices else None
                row["finish_reason"] = response.choices[0].finish_reason if response.choices else None
            if inspect_messages is not None:
                row["input_audit"] = inspect_messages(kwargs["messages"])
            trace["completions"].append(row)
            return response

        def ask(arm, query, turns, level, mode):
            api.retriever.col = collections[arm]
            body = {"query": query, "level": level, "history": turns}
            if arm == "current":
                body.update(retrieval="hybrid", teaching="stepwise")
            trace.update(retrieval_ms=0.0, retrieved=[], completions=[])
            endpoint = "/api/chat/guided" if mode == "guided" else "/api/chat"
            start = perf_counter()
            response = client.post(endpoint, json=body)
            elapsed_ms = round((perf_counter() - start) * 1000, 2)
            data = response.json()
            answer = data.get("answer", "")
            metrics = {**trace, "elapsed_ms": elapsed_ms, "retrieval_ms": round(trace["retrieval_ms"], 2)}
            if not response.is_success or not answer or answer.startswith("生成失败："):
                known_errors = {"Invalid teaching JSON.", "Expected steps and next_question.", "Invalid teaching fields.",
                                "逐次就座的推导未按路径概率加权。",
                                "未能核对题面除法顺序。",
                                "资料包条目与指定出处未能核对。",
                                "指定志愿者安排的概率未能核对。",
                                "This level requires a single next question and at most one step.",
                                "A complete explanation requires steps and an empty next_question.",
                                "Expected a single short next question.",
                                "Explanation requires steps or a clarification question.",
                                "The next question contains an evidence marker or a final-answer marker.",
                                "Each step requires text and evidence_ids.", "Invalid step text or inline evidence marker.",
                                "Evidence IDs must be strings.", "A hint must fit one step and omit explicit final-answer markers."}
                reason = answer.removeprefix("生成失败：")
                return {**metrics, "status": "error", "http_status": response.status_code,
                        "error": reason if reason in known_errors else ("generation_or_format" if response.is_success else "http")}
            if arm == "current" and (data.get("retrieval"), data.get("teaching")) != ("hybrid", "stepwise"):
                raise ValueError("Incorrect current service mode.")
            if arm == "v1" and "teaching" in data:
                raise ValueError("The baseline should use the original teaching request.")
            return {"status": "ok", **data, **metrics}

        def history(rows):
            turns = []
            for row in rows:
                turns.extend([{"role": "user", "content": row["query"]}, {"role": "assistant", "content": row["answer"]}])
            return turns

        with patch.object(api.retriever, "search", side_effect=tracked_search), patch.object(completion_api, "create", side_effect=tracked_completion):
            print("Indexes verified. Warming each selected path before serial timing.", flush=True)
            for arm in arms:
                if ask(arm, "计算 2+3，写一个简单等式。", [], 3, "explain")["status"] != "ok":
                    raise RuntimeError(f"The {arm} warm-up did not produce a valid answer.")
            for n, case in enumerate(cases):
                item = state["items"].setdefault(case["id"], {"category": case["category"], "arms": {arm: [] for arm in arms}})
                for i, turn in enumerate(case["turns"]):
                    order = arms if (n + i) % 2 == 0 else arms[::-1]
                    query = "\n\n".join(filter(None, (case["problem"] if i == 0 else "", turn["query"])))
                    for arm in order:
                        rows = item["arms"][arm]
                        if len(rows) > i and rows[i]["status"] == "ok":
                            if rows[i]["query"] != query:
                                raise ValueError("Saved turn does not match the fixed question.")
                            continue
                        if len(rows) < i or any(row["status"] != "ok" for row in rows[:i]):
                            continue
                        turns = [*case.get("initial_history", []), *history(rows[:i])]
                        reply = ask(arm, query, turns, turn["level"], case["mode"])
                        row = {"turn": i + 1, "level_requested": turn["level"], "query": query, **reply}
                        if len(rows) > i:
                            previous = rows[i]
                            failed = {key: previous[key] for key in ("elapsed_ms", "retrieval_ms", "completions", "http_status", "error")}
                            row["failed_attempts"] = previous.get("failed_attempts", []) + [failed]
                        rows[i:] = [row]
                        write_json(results, state)
                        print(f"{case['id']} turn {i + 1} {arm}: {reply['status']} ({reply['elapsed_ms']} ms)", flush=True)

    write_json(output_dir / "timing.json", latency_summary(state, arms=arms))
    if any(
        len(state["items"][case["id"]]["arms"][arm]) != len(case["turns"])
        or (not allow_response_errors and any(
            row["status"] != "ok" for row in state["items"][case["id"]]["arms"][arm]
        ))
        for case in cases for arm in arms
    ):
        raise RuntimeError("One or more conversations are incomplete. Re-run to resume the failed turns.")
    resolved_models = {
        c["model"] for item in state["items"].values() for rows in item["arms"].values() for row in rows for c in row["completions"]
    }
    if len(resolved_models) != 1 or not all(resolved_models):
        raise ValueError("Matched timing and answer comparisons require one actual model.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--complete-clarifications", action="store_true",
                        help="Add the previously frozen follow-ups to the one-turn missing-information cases.")
    args = parser.parse_args()
    cases = load_cases()
    if args.complete_clarifications:
        followups = read_json(CLARIFICATION_FOLLOWUPS)
        for case in cases:
            if case["category"] == "missing" and len(case["turns"]) == 1:
                check = followups[case["id"]]
                case["turns"].append({"level": 3, "query": check["query"], "checkpoint": check["expected"]})
    raw, base = load_corpus()
    additions, refs, examples = load_knowledge(len(base))
    knowledge = read_json(KNOWLEDGE_RUN / "knowledge_manifest.json")
    if digest(raw) != knowledge["base_corpus_sha256"] or refs != knowledge["added"]:
        raise ValueError("The two indexes must match the frozen original and supplemented content.")
    audit_new_questions(cases, base, examples, args.output_dir)
    if args.audit_only:
        return

    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, DEEPSEEK_API_KEY, DEEPSEEK_MODEL, EMBEDDING_PRECISION, TOP_K

    if not DEEPSEEK_API_KEY or CHROMA_DIR.name != SUPPLEMENTED_INDEX:
        raise ValueError("Configure the DeepSeek key and the supplemented index first.")
    index_hashes = {"v1": knowledge["base_corpus_sha256"], "current": knowledge["corpus_sha256"]}
    for arm, path in (("v1", CHROMA_DIR.with_name(ORIGINAL_INDEX)), ("current", CHROMA_DIR)):
        if read_json(path / "evaluation_manifest.json") != {"corpus_sha256": index_hashes[arm], "embedding_precision": EMBEDDING_PRECISION}:
            raise ValueError(f"Unexpected manifest for the {arm} index.")
    sources = ("src/api/main.py", "src/rag/retriever.py", "src/rag/hybrid.py", "src/rag/generator.py", "src/rag/prompts.py", "src/rag/teaching.py")
    if args.complete_clarifications:
        sources += ("config.py", "src/rag/conversation.py", "src/rag/telescoping.py")
    settings = {
        "cases_sha256": digest(CASES.read_bytes()), "regression_source_sha256": digest(STEPWISE_CASES.read_bytes()),
        "index_sha256": index_hashes, "source_sha256": {key: digest((ROOT / key).read_bytes()) for key in sources},
        "model_requested": DEEPSEEK_MODEL, "temperature": 0.3, "embedding_precision": EMBEDDING_PRECISION,
        "v1_global_top_k": TOP_K, "sympy": False, "serial": True,
    }
    if args.complete_clarifications:
        settings["clarification_followups_sha256"] = digest(CLARIFICATION_FOLLOWUPS.read_bytes())
        write_json(args.output_dir / "suite.json", {"cases": cases})
    compare(cases, base, additions, settings, CHROMA_DIR, args.output_dir)


if __name__ == "__main__":
    main()
