"""Replay matched single-turn and guided teaching cases through FastAPI."""

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from time import perf_counter
from unittest.mock import patch

from eval_ablation import verify_index
from eval_teaching_knowledge import OUT as KNOWLEDGE_RUN
from eval_teaching_knowledge import SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, write_json

OUT = ROOT / "data" / "eval" / "stepwise_teaching"
CASES = OUT / "cases.json"
RESULTS = OUT / "responses.json"
VARIANTS = ("v1", "stepwise")


def compare(cases, corpus, settings, *, variants=VARIANTS, result_path=RESULTS):
    from fastapi.testclient import TestClient

    from src.api import main as api

    state = {"settings": settings, "model_returned": [], "items": {}}
    if result_path.exists():
        state = read_json(result_path)
        if state["settings"] != settings:
            raise ValueError("The saved set was generated with different inputs or code.")
    logging.getLogger("src.rag.generator").setLevel(logging.CRITICAL)
    locks = Lock()
    returned = set(state["model_returned"])

    with TestClient(api.app) as client:
        verify_index(api.retriever.col, corpus)
        api.generator.sympy_tool = None
        completions = api.generator.client.chat.completions
        create = completions.create

        def create_and_track(**kwargs):
            result = create(**kwargs)
            if result.model:
                with locks:
                    returned.add(result.model)
            return result

        def replay(case, variant, rows):
            history = []
            for row in rows:
                history.extend([{"role": "user", "content": row["query"]}, {"role": "assistant", "content": row["answer"]}])
            for i, turn in enumerate(case["turns"][len(rows):], len(rows) + 1):
                query = "\n\n".join(filter(None, (case["problem"] if i == 1 else "", turn["query"])))
                endpoint = "/api/chat/guided" if case["mode"] == "guided" else "/api/chat"
                request = {"query": query, "level": turn["level"], "history": history,
                           "retrieval": settings["retrieval"], "teaching": variant}
                started = perf_counter()
                for _ in range(2):
                    response = client.post(endpoint, json=request)
                    data = response.json()
                    answer = data.get("answer", "")
                    if response.is_success and answer and not answer.startswith("生成失败："):
                        break
                else:
                    safe_errors = {
                        "Invalid teaching JSON.", "Expected steps and next_question.", "Invalid teaching fields.",
                        "This level requires a single next question and at most one step.",
                        "A complete explanation requires steps and an empty next_question.",
                        "The next question contains an evidence marker or a final-answer marker.",
                        "Each step requires text and evidence_ids.", "Invalid step text or inline evidence marker.",
                        "Evidence IDs must be strings.", "A hint must fit one step and omit explicit final-answer markers.",
                    }
                    reason = answer.removeprefix("生成失败：")
                    detail = reason if reason in safe_errors else f"HTTP {response.status_code}"
                    raise RuntimeError(f"{case['id']} {variant} turn {i} failed repeatedly ({detail}).")
                if data.get("retrieval") != settings["retrieval"] or (variant == "stepwise" and data.get("teaching") != variant):
                    raise ValueError(f"Wrong service configuration for {case['id']} / {variant}.")
                row = {"turn": i, "requested_level": turn["level"], "query": query,
                       "elapsed_s": round(perf_counter() - started, 3), **data}
                with locks:
                    rows.append(row)
                    state["model_returned"] = sorted(returned)
                    write_json(result_path, state)
                    print(f"{case['id']} {variant} {i}/{len(case['turns'])}", flush=True)
                history.extend([{"role": "user", "content": query}, {"role": "assistant", "content": answer}])

        client.post("/api/search", json={"query": "高中数学公式", "retrieval": settings["retrieval"]}).raise_for_status()
        jobs = [(case, variant, state["items"].setdefault(case["id"], {}).setdefault(variant, []))
                for case in cases for variant in variants]
        with patch.object(completions, "create", side_effect=create_and_track), ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(replay, case, variant, rows) for case, variant, rows in jobs]
            for future in as_completed(futures):
                future.result()

    if len(state["model_returned"]) != 1:
        raise ValueError("Both teaching strategies must use the same resolved model.")
    for case in cases:
        histories = [state["items"][case["id"]][variant] for variant in variants]
        if any(len(rows) != len(case["turns"]) for rows in histories) or any(
            len({(row["query"], tuple(row["retrieved_evidence_ids"])) for row in turn}) != 1
            for turn in zip(*histories, strict=True)
        ):
            raise ValueError(f"Unmatched questions or retrieved chunks for {case['id']}.")
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    cases = read_json(CASES)["cases"]
    base_raw, base = load_corpus()
    additions, refs, examples = load_knowledge(len(base))
    knowledge = read_json(KNOWLEDGE_RUN / "knowledge_manifest.json")
    recaps = read_json(KNOWLEDGE_RUN / "responses.json")
    if digest(base_raw) != knowledge["base_corpus_sha256"] or refs != knowledge["added"]:
        raise ValueError("Knowledge index sources differ from the frozen supplement.")
    hashes = {"cases_sha256": digest(CASES.read_bytes()), "corpus_sha256": knowledge["corpus_sha256"]}
    audit_pool = base + [dict(type="question", question=ex["stem"], id=ex["id"], source="知识库新增例题") for ex in examples]
    audit = nearest_matches([{"id": case["id"], "stem": case["problem"]} for case in cases], audit_pool)
    write_json(OUT / "overlap_audit.json", {**hashes, "items": audit})
    if not all(row["accepted"] for row in audit):
        raise ValueError("One teaching case is too close to a question or a worked example in the index.")
    if args.audit_only:
        return

    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, DEEPSEEK_API_KEY, DEEPSEEK_MODEL, EMBEDDING_PRECISION

    if not DEEPSEEK_API_KEY:
        raise ValueError("Set DEEPSEEK_API_KEY in the project's .env file.")
    if CHROMA_DIR.name != SUPPLEMENTED_INDEX or read_json(CHROMA_DIR / "evaluation_manifest.json") != {
        "corpus_sha256": hashes["corpus_sha256"], "embedding_precision": EMBEDDING_PRECISION,
    }:
        raise ValueError("Use the same index and precision as the completed knowledge experiment.")
    original_hashes = recaps["settings"]["source_sha256"]
    retrieval_hashes = {key: digest((ROOT / key).read_bytes()) for key in ("src/rag/retriever.py", "src/rag/hybrid.py")}
    if any(original_hashes[key] != value for key, value in retrieval_hashes.items()):
        raise ValueError("The retrieval algorithms must match the prior knowledge experiment.")
    files = ("src/api/main.py", "src/rag/generator.py", "src/rag/prompts.py", "src/rag/teaching.py")
    settings = {
        **hashes, "retrieval": "hybrid", "requested_model": DEEPSEEK_MODEL, "temperature": 0.3, "sympy": False,
        "embedding_precision": EMBEDDING_PRECISION, "retrieval_sha256": retrieval_hashes,
        "teaching_sha256": {path: digest((ROOT / path).read_bytes()) for path in files},
    }
    compare(cases, base + additions, settings)


if __name__ == "__main__":
    main()
