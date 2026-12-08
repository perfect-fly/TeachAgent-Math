"""Compare both retrieval choices through the actual single-turn teaching API."""

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter
from unittest.mock import patch

from eval_ablation import verify_index
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, write_json

OUT = ROOT / "data" / "eval" / "teaching_retrieval"
QUERIES = OUT / "queries.json"
RESULTS = OUT / "responses.json"
MODES = ("v1", "hybrid")


def compare(benchmark, corpus, hashes, *, modes=MODES, result_path=RESULTS):
    sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient

    from config import CHROMA_DIR, DEEPSEEK_API_KEY, DEEPSEEK_MODEL, EMBEDDING_PRECISION
    from src.api import main as api

    if not DEEPSEEK_API_KEY:
        raise RuntimeError("The project .env needs a DeepSeek API key.")
    manifest = json.loads((CHROMA_DIR / "evaluation_manifest.json").read_text(encoding="utf-8"))
    if manifest != {"corpus_sha256": hashes["corpus_sha256"], "embedding_precision": EMBEDDING_PRECISION}:
        raise ValueError("Use the frozen corpus index and its matching embedding precision.")
    logging.getLogger("src.rag.generator").setLevel(logging.CRITICAL)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = {
        **hashes, "requested_model": DEEPSEEK_MODEL, "temperature": 0.3,
        "sympy": False, "endpoint": "/api/chat", "citation_format": "evidence_id", "history": [],
        "embedding_precision": EMBEDDING_PRECISION,
    }
    source_hashes = {
        path: digest((ROOT / path).read_bytes()) for path in (
            "src/api/main.py", "src/rag/retriever.py", "src/rag/hybrid.py", "src/rag/generator.py", "src/rag/prompts.py",
        )
    }
    settings["source_sha256"] = source_hashes
    output = {"settings": settings, "model_returned": [], "items": {}}
    if result_path.exists():
        output = json.loads(result_path.read_text(encoding="utf-8"))
        if output["settings"] != settings:
            raise ValueError("Existing results use a different benchmark or service implementation.")

    with TestClient(api.app) as client:
        verify_index(api.retriever.col, corpus)
        api.generator.sympy_tool = None
        completions = api.generator.client.chat.completions
        create = completions.create

        def create_and_track(**kwargs):
            result = create(**kwargs)
            if result.model:
                returned_models.add(result.model)
            return result

        returned_models = set(output["model_returned"])

        def ask(mode, item):
            start = perf_counter()
            response = client.post("/api/chat", json={"query": item["query"], "retrieval": mode})
            data = response.json()
            answer = data.get("answer", "")
            if response.status_code != 200 or not answer or answer.startswith("生成失败："):
                return {"status": "error", "api_status": response.status_code}
            if data.get("retrieval") != mode or not data.get("retrieved_evidence_ids"):
                raise ValueError(f"Missing retrieval metadata for {mode} / {item['id']}.")
            return {"status": "ok", "elapsed_s": round(perf_counter() - start, 3), **data}

        def record(mode, item, result):
            output["items"].setdefault(item["id"], {})[mode] = result
            output["model_returned"] = sorted(returned_models)
            write_json(result_path, output)
            print(f"{item['id']} {mode}: {result['status']}", flush=True)

        jobs = [(mode, item) for item in benchmark["items"] for mode in modes
                if output["items"].get(item["id"], {}).get(mode, {}).get("status") != "ok"]
        with patch.object(completions, "create", side_effect=create_and_track):
            # Heat both retrieval paths before timing the question batch.
            print("Verified index. Initializing retrieval.", flush=True)
            for mode in modes:
                reply = client.post("/api/search", json={"query": "高中数学公式", "retrieval": mode})
                reply.raise_for_status()
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = {pool.submit(ask, mode, item): (mode, item) for mode, item in jobs}
                for future in as_completed(futures):
                    mode, item = futures[future]
                    record(mode, item, future.result())
            for mode, item in jobs:
                if output["items"][item["id"]][mode]["status"] != "ok":
                    record(mode, item, ask(mode, item))

    if len(output["model_returned"]) != 1 or any(
        output["items"].get(item["id"], {}).get(mode, {}).get("status") != "ok"
        for item in benchmark["items"] for mode in modes
    ):
        raise RuntimeError("The run requires a successful response for each requested case and one resolved model.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    raw = QUERIES.read_bytes()
    benchmark = json.loads(raw)
    corpus_raw, corpus = load_corpus()
    hashes = {"query_sha256": digest(raw), "corpus_sha256": digest(corpus_raw)}
    if benchmark["corpus_sha256"] != hashes["corpus_sha256"]:
        raise ValueError("Benchmark snapshot differs from the archived corpus.")
    items = benchmark["items"]
    if len(items) != 8 or len({item["id"] for item in items}) != len(items):
        raise ValueError("Expected eight distinct teaching cases.")
    audit = nearest_matches([{"id": item["id"], "stem": item["query"]} for item in items], corpus)
    write_json(OUT / "overlap_audit.json", {**hashes, "items": audit})
    if not all(row["accepted"] for row in audit):
        raise ValueError("A teaching question is too close to a corpus question.")
    if not args.audit_only:
        compare(benchmark, corpus, hashes)


if __name__ == "__main__":
    main()
