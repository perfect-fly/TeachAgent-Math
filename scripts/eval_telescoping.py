"""Replay the telescoping regression and historic failures with no test-side retry."""

import logging
import sys
from time import perf_counter
from unittest.mock import patch

from eval_ablation import verify_index
from eval_acceptance import CASES as ACCEPTANCE_CASES, RESULTS as ACCEPTANCE_RESULTS, load_cases
from eval_clarification import RESULTS as CLARIFICATION_RESULTS
from eval_teaching_knowledge import OUT as KNOWLEDGE_RUN
from eval_teaching_knowledge import SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, write_json

OUT = ROOT / "data" / "eval" / "telescoping"
CASES = OUT / "cases.json"
RESULTS = OUT / "responses.json"


def history_from(rows):
    return [message for row in rows for message in (
        {"role": "user", "content": row["query"]}, {"role": "assistant", "content": row["answer"]},
    )]


def run_cases(suite, old, corpus, settings):
    from fastapi.testclient import TestClient

    from src.api import main as api

    existing = {case["id"]: case for case in load_cases()}
    state = {"settings": settings, "cases": {}, "failure_replays": {}}
    if RESULTS.exists():
        state = read_json(RESULTS)
        if state["settings"] != settings:
            raise ValueError("Saved results use different inputs or production code.")

    logging.getLogger("src.rag.generator").setLevel(logging.CRITICAL)
    with TestClient(api.app) as client:
        verify_index(api.retriever.col, corpus)
        api.generator.sympy_tool = None
        client.post("/api/search", json={"query": "高中数学公式", "retrieval": "hybrid"}).raise_for_status()
        completion_api = api.generator.client.chat.completions
        create = completion_api.create
        calls = []

        def track(**kwargs):
            response = create(**kwargs)
            calls.append(response.model)
            return response

        def ask(query, history, mode, level):
            calls.clear()
            endpoint = "/api/chat/guided" if mode == "guided" else "/api/chat"
            started = perf_counter()
            response = client.post(endpoint, json={
                "query": query, "history": history, "level": level, "retrieval": "hybrid", "teaching": "stepwise",
            })
            data = response.json()
            metrics = {"query": query, "level_requested": level, "http_status": response.status_code,
                       "elapsed_ms": round((perf_counter() - started) * 1000, 2), "completions": list(calls)}
            answer = data.get("answer", "")
            if not response.is_success or not answer or answer.startswith("生成失败："):
                # Keep the failed request without copying raw provider exception details.
                return {**metrics, "status": "error", "answer": "生成失败", "error": "generation_or_format"}
            if (data.get("retrieval"), data.get("teaching")) != ("hybrid", "stepwise"):
                raise ValueError("Request was handled by the wrong teaching mode.")
            return {**data, **metrics, "status": "ok"}

        with patch.object(completion_api, "create", side_effect=track):
            for case in [existing[suite["original_case"]], *suite["new_cases"]]:
                rows = state["cases"].setdefault(case["id"], [])
                for i, turn in enumerate(case["turns"][len(rows):], len(rows)):
                    query = "\n\n".join(filter(None, (case["problem"] if i == 0 else "", turn["query"])))
                    row = ask(query, history_from(rows), case["mode"], turn["level"])
                    rows.append({"turn": i + 1, **row})
                    write_json(RESULTS, state)
                    print(f"{case['id']} {i + 1}/{len(case['turns'])}: {row['status']}", flush=True)

            for replay in suite["failure_replays"]:
                if replay["id"] in state["failure_replays"]:
                    continue
                orig_rows = old["items"][replay["source"]]["arms"]["current"]
                i = replay["turn"] - 1
                original = orig_rows[i]
                if not original["failed_attempts"]:
                    raise ValueError("Expected a previously failed request for the frozen replay.")
                context = history_from(orig_rows[:i])
                row = ask(original["query"], context, "guided", original["level_requested"])
                state["failure_replays"][replay["id"]] = {
                    "case": replay["source"], "turn": replay["turn"], "history": context,
                    "previous_failed_attempts": original["failed_attempts"],
                    **row,
                }
                write_json(RESULTS, state)
                print(f"{replay['id']}: {row['status']}", flush=True)

    resolved = {model for entries in (*state["cases"].values(), state["failure_replays"].values())
                for row in entries for model in row["completions"]}
    previous_models = {call["model"] for item in old["items"].values() for row in item["arms"]["current"] for call in row["completions"]}
    if resolved != previous_models:
        raise ValueError("The replay used a different resolved model.")


def audit_new(suite, base, examples):
    previous_dir = ROOT / "data" / "eval"
    previous = []
    for path in ("independent_v1_1/questions.json", "independent_retrieval/queries.json", "retrieval_followup/development.json",
                 "teaching_retrieval/queries.json", "stepwise_teaching/cases.json", "acceptance/cases.json"):
        data = read_json(previous_dir / path)
        for row in data.get("items", data.get("cases", data.get("fresh", []))):
            previous.append({"type": "question", "question": row.get("stem") or row.get("query") or row["problem"],
                             "id": row["id"], "source": path})
    pool = base + previous + [{"type": "question", "question": row["stem"], "id": row["id"], "source": "knowledge/example"}
                              for row in examples]
    audited = nearest_matches([{"id": case["id"], "stem": case["problem"]} for case in suite["new_cases"]], pool)
    write_json(OUT / "overlap_audit.json", {"cases_sha256": digest(CASES.read_bytes()), "items": audited})
    if not all(row["accepted"] for row in audited):
        raise ValueError("New telescoping question is too close to an indexed or previously evaluated one.")


def main():
    suite = read_json(CASES)
    raw, base = load_corpus()
    additions, refs, examples = load_knowledge(len(base))
    audit_new(suite, base, examples)
    if sys.argv[1:] == ["--audit-only"]:
        return

    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, DEEPSEEK_API_KEY, DEEPSEEK_MODEL, EMBEDDING_PRECISION

    old = read_json(ACCEPTANCE_RESULTS)
    last = read_json(CLARIFICATION_RESULTS)["settings"]
    knowledge = read_json(KNOWLEDGE_RUN / "knowledge_manifest.json")
    corpus_sha = knowledge["corpus_sha256"]
    if digest(raw) != knowledge["base_corpus_sha256"] or refs != knowledge["added"]:
        raise ValueError("Original or supplementary knowledge content differs.")
    if not DEEPSEEK_API_KEY or CHROMA_DIR.name != SUPPLEMENTED_INDEX or read_json(CHROMA_DIR / "evaluation_manifest.json") != {
        "corpus_sha256": corpus_sha, "embedding_precision": EMBEDDING_PRECISION,
    } or old["settings"]["index_sha256"]["current"] != corpus_sha:
        raise ValueError("Use the same index and DeepSeek configuration as acceptance.")
    if DEEPSEEK_MODEL != old["settings"]["model_requested"] or EMBEDDING_PRECISION != old["settings"]["embedding_precision"]:
        raise ValueError("Model or precision differs from acceptance.")
    retrieval_sha = {file: digest((ROOT / file).read_bytes()) for file in ("src/rag/retriever.py", "src/rag/hybrid.py")}
    if retrieval_sha != last["retrieval_sha256"]:
        raise ValueError("Retrieval code differs from the previous evaluation.")
    generator_sha = digest((ROOT / "src/rag/generator.py").read_bytes())
    if generator_sha != last["teaching_sha256"]["src/rag/generator.py"]:
        raise ValueError("Generation or failure handling differs from the previous evaluation.")
    settings = {
        "cases_sha256": digest(CASES.read_bytes()), "original_cases_sha256": digest(ACCEPTANCE_CASES.read_bytes()),
        "acceptance_results_sha256": digest(ACCEPTANCE_RESULTS.read_bytes()), "corpus_sha256": corpus_sha,
        "retrieval_sha256": retrieval_sha, "generator_sha256": generator_sha,
        "teaching_sha256": digest((ROOT / "src/rag/teaching.py").read_bytes()),
        "requested_model": DEEPSEEK_MODEL, "temperature": 0.3, "embedding_precision": EMBEDDING_PRECISION,
        "sympy": False, "test_retries": 0,
    }
    run_cases(suite, old, base + additions, settings)


if __name__ == "__main__":
    main()
