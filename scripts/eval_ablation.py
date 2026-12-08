"""Audit and run the fixed independent Base vs v1 RAG evaluation."""

import argparse
import json
import logging
import os
import re
import runpy
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from analyze_ablation import RESULT_PATH, summarize
from independent_eval_data import (
    CHOICES,
    EVAL_DIR,
    INDEX_INPUT,
    ROOT,
    audit,
    digest,
    load_benchmark,
    load_corpus,
    write_json,
)

AUDIT_PATH = EVAL_DIR / "overlap_audit.json"
EVAL_INDEX = Path(os.environ.get("INDEPENDENT_EVAL_INDEX_DIR", INDEX_INPUT.parent / "independent_v1_1_chroma"))
INDEX_MANIFEST = EVAL_INDEX / "evaluation_manifest.json"
FORMAT_INSTRUCTION = (
    "这是单选题。如果能确定答案，请在最后单独一行写“最终答案：X”，"
    "其中 X 是 A、B、C、D 之一。无法确定时写“最终答案：未知”。"
)
FINAL_OPTION = re.compile(
    r"^[ \t]*(?:\*\*)?最终答案[ \t]*[:：][ \t]*(?:\*\*)?"
    r"(未知|[A-D])[ \t]*(?:\*\*)?[ \t]*[。.]?[ \t]*$",
    re.MULTILINE | re.IGNORECASE,
)


def final_option(answer):
    explicit = {option.upper() for option in FINAL_OPTION.findall(answer)}
    if len(explicit) == 1 and "未知" not in explicit:
        return explicit.pop()
    return None


def question_text(item):
    options = "\n".join(f"{letter}. {item['choices'][letter]}" for letter in CHOICES)
    return f"{item['stem']}\n\n{options}"


def verify_index(collection, corpus):
    if collection.count() != len(corpus):
        raise ValueError("Chroma index count differs from the audited corpus. Build the v1 index from the audited snapshot.")
    metadata_keys = ("type", "source", "year", "exam", "qtype", "qno")
    for offset in range(0, len(corpus), 512):
        batch = corpus[offset:offset + 512]
        ids = [f"doc-{number:06d}" for number in range(offset, offset + len(batch))]
        result = collection.get(ids=ids, include=["documents", "metadatas"])
        actual = {
            doc_id: (text, metadata)
            for doc_id, text, metadata in zip(result["ids"], result["documents"], result["metadatas"], strict=True)
        }
        for doc_id, doc in zip(ids, batch, strict=True):
            expected_metadata = {key: str(doc.get(key, "")) for key in metadata_keys}
            if actual.get(doc_id) != (doc["text"], expected_metadata):
                raise ValueError(f"Index document {doc_id} differs from the audited corpus.")


def embedding_precision(device):
    if device.startswith("cuda"):
        import torch

        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def build_evaluation_index(corpus_sha):
    sys.path.insert(0, str(ROOT))
    from config import EMBEDDING_DEVICE

    if INDEX_MANIFEST.exists():
        raise ValueError(f"Evaluation index already exists: {EVAL_INDEX}")
    with embedding_precision(EMBEDDING_DEVICE):
        runpy.run_path(str(ROOT / "scripts" / "build_index.py"), run_name="__main__")
    if not any(EVAL_INDEX.rglob("header.bin")):
        raise ValueError("Chroma did not persist the HNSW index. On Windows, check for a non-ASCII path.")
    write_json(INDEX_MANIFEST, {
        "corpus_sha256": corpus_sha,
        "embedding_precision": "bfloat16_autocast" if EMBEDDING_DEVICE.startswith("cuda") else "float32",
    })


def model_runner(corpus, corpus_sha):
    sys.path.insert(0, str(ROOT))

    from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL

    if not DEEPSEEK_API_KEY or DEEPSEEK_API_KEY.startswith("your_"):
        raise RuntimeError("Set DEEPSEEK_API_KEY in the project's ignored .env file.")
    from src.rag.generator import Generator
    from src.rag.prompts import SYSTEM_EXPLAIN, build_user_prompt

    logging.getLogger("src.rag.generator").setLevel(logging.CRITICAL)

    class EvaluationGenerator(Generator):
        def __init__(self):
            # Both arms disable SymPy so the comparison isolates retrieval.
            super().__init__(retriever=None)
            self.trace = threading.local()

        def _chat(self, system, user):
            self.trace.model = None
            self.trace.prompt_tokens = None
            self.trace.error = None
            try:
                response = self.client.chat.completions.create(
                    model=DEEPSEEK_MODEL,
                    messages=[
                        {"role": "system", "content": system + "\n\n" + FORMAT_INSTRUCTION},
                        {"role": "user", "content": user},
                    ],
                    temperature=0.3,
                    timeout=120,
                )
            except Exception as error:
                status = getattr(error, "status_code", None)
                self.trace.error = f"{type(error).__name__} HTTP {status}" if status else type(error).__name__
                raise
            self.trace.model = response.model
            self.trace.prompt_tokens = response.usage.prompt_tokens if response.usage else None
            return (response.choices[0].message.content or "").strip()

    generator = EvaluationGenerator()
    try:
        generator._chat("只需回复 OK。", "连通性检查")
    except Exception:
        raise RuntimeError(f"DeepSeek generation preflight failed: {generator.trace.error}") from None
    resolved_model = generator.trace.model
    if not resolved_model:
        raise RuntimeError("The provider did not identify the model used for the preflight.")

    from src.rag.retriever import MODEL_PATH, Retriever
    from config import EMBEDDING_DEVICE, TOP_K

    precision = "bfloat16_autocast" if EMBEDDING_DEVICE.startswith("cuda") else "float32"
    if not INDEX_MANIFEST.exists():
        raise ValueError("Build the dedicated evaluation index first with --build-index.")
    index_info = json.loads(INDEX_MANIFEST.read_text(encoding="utf-8"))
    if index_info != {"corpus_sha256": corpus_sha, "embedding_precision": precision}:
        raise ValueError("Evaluation corpus or embedding precision differs from the built index.")

    class SerializedRetriever(Retriever):
        def __init__(self):
            super().__init__()
            self.search_lock = threading.Lock()

        def search(self, query, top_k=TOP_K):
            started = perf_counter()
            with self.search_lock, embedding_precision(EMBEDDING_DEVICE):
                chunks = super().search(query, top_k=top_k)
            generator.trace.retrieval_s = round(perf_counter() - started, 4)
            generator.trace.retrieved_chunks = chunks
            return chunks

    retriever = SerializedRetriever()
    verify_index(retriever.col, corpus)
    generator.retriever = retriever

    def run_item(mode, item):
        text = question_text(item)
        started = perf_counter()
        answer = ""
        candidates = []
        trace = generator.trace
        trace.model = trace.prompt_tokens = trace.error = None
        trace.retrieval_s = None
        trace.retrieved_chunks = []
        try:
            if mode == "base":
                answer = generator._chat(SYSTEM_EXPLAIN, build_user_prompt(text, ""))
            else:
                response = generator.answer(text, mode="explain")
                answer = response["answer"]
                candidates = [
                    {"id": chunk["id"], "type": chunk["type"], "distance": chunk["distance"], **citation}
                    for chunk, citation in zip(trace.retrieved_chunks, response["citations"], strict=True)
                ]
        except Exception as error:
            trace.error = trace.error or type(error).__name__
        if not trace.error and trace.model != resolved_model:
            trace.error = "The provider resolved a different model from the preflight."
        if trace.error:
            answer = ""

        prediction = final_option(answer)
        return {
            "question_id": item["id"],
            "topic": item["topic"],
            "gold": item["answer"],
            "prediction": prediction,
            "ok": prediction == item["answer"],
            "status": "error" if trace.error else ("scored" if prediction else "unparsed"),
            "error": trace.error,
            "answer": answer,
            "retrieved_candidates": candidates,
            "model": trace.model,
            "prompt_tokens": trace.prompt_tokens,
            "retrieval_s": trace.retrieval_s,
            "latency_s": round(perf_counter() - started, 4),
        }

    settings = {
        "model_requested": DEEPSEEK_MODEL,
        "model_returned": resolved_model,
        "provider_host": urlsplit(DEEPSEEK_BASE_URL).hostname,
        "temperature": 0.3,
        "sympy": False,
        "rag_top_k": TOP_K,
        "embedding_model": Path(MODEL_PATH).name if Path(MODEL_PATH).is_absolute() else MODEL_PATH,
        "embedding_device": EMBEDDING_DEVICE,
        "embedding_precision": precision,
        "answer_contract": FORMAT_INSTRUCTION,
        "dependencies": {
            name: version(name)
            for name in ("chromadb", "openai", "sentence-transformers", "torch", "transformers")
        },
    }
    return settings, run_item


def run_comparison(benchmark, hashes, corpus, workers):
    settings, run_item = model_runner(corpus, hashes["corpus_sha256"])
    items = benchmark["items"]
    question_ids = [item["id"] for item in items]
    run_config = {"benchmark_id": benchmark["benchmark_id"], **hashes, **settings}
    if RESULT_PATH.exists():
        result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
        if result["configuration"] != run_config or result["question_ids"] != question_ids:
            raise ValueError(f"Existing result uses another configuration: {RESULT_PATH}")
        summarize(result["details"], question_ids)
    else:
        result = {"configuration": run_config, "question_ids": question_ids, "details": {"base": [], "rag": []}}

    rows = {
        mode: {row["question_id"]: row for row in details}
        for mode, details in result["details"].items()
    }
    todo = [
        item for item in items
        if any(item["id"] not in group or group[item["id"]]["status"] == "error" for group in rows.values())
    ]

    def compare(item):
        return item["id"], {mode: run_item(mode, item) for mode in rows}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(compare, item) for item in todo]
        for future in as_completed(futures):
            qid, pair = future.result()
            for mode, row in pair.items():
                rows[mode][qid] = row
            result["details"] = {
                mode: [group[key] for key in question_ids if key in group]
                for mode, group in rows.items()
            }
            result["summary"] = summarize(result["details"], question_ids)
            result["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(RESULT_PATH, result)
            statuses = " ".join(f"{mode}={row['status']}" for mode, row in pair.items())
            print(f"{qid}: {statuses} ({result['summary']['recorded_pairs']}/{len(question_ids)})", flush=True)

    result["summary"] = summarize(result["details"], question_ids)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return int(result["summary"]["comparable_pairs"] != len(question_ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true", help="Check all stems without loading models.")
    parser.add_argument("--prepare-corpus", action="store_true", help="Extract the audited archive corpus for build_index.py.")
    parser.add_argument("--build-index", action="store_true", help="Build an isolated index from the audited archive.")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()

    benchmark, benchmark_sha = load_benchmark()
    corpus_raw, corpus = load_corpus()
    review = audit(benchmark, benchmark_sha, corpus_raw, corpus)
    write_json(AUDIT_PATH, review)
    print(f"Duplicate audit: {review['accepted']} kept, {review['rejected']} flagged. {AUDIT_PATH}", flush=True)
    if review["rejected"]:
        parser.error("Near-duplicate candidates flagged. Review overlap_audit.json before running.")
    if args.prepare_corpus or args.build_index:
        INDEX_INPUT.parent.mkdir(parents=True, exist_ok=True)
        if not INDEX_INPUT.exists():
            with INDEX_INPUT.open("xb") as output:
                output.write(corpus_raw)
        elif digest(INDEX_INPUT.read_bytes()) != review["corpus_sha256"]:
            parser.error(f"Refusing to replace a different corpus at {INDEX_INPUT}.")
        print(f"Audited corpus prepared: {INDEX_INPUT}")
    if args.audit_only and not args.build_index:
        return 0

    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    hashes = {key: review[key] for key in ("benchmark_sha256", "corpus_sha256")}
    try:
        if not EVAL_INDEX.resolve().is_relative_to(INDEX_INPUT.parent.resolve()):
            parser.error("The evaluation index must stay inside the project's data/processed directory.")
        EVAL_INDEX.mkdir(parents=True, exist_ok=True)
        os.environ["CHROMA_DIR"] = str(EVAL_INDEX)
        if args.build_index:
            build_evaluation_index(review["corpus_sha256"])
            return 0
        if args.prepare_corpus:
            return 0
        return run_comparison(benchmark, hashes, corpus, args.workers)
    except (ImportError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
