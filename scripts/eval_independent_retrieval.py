"""Compare v1 dense retrieval, BM25/RRF, and BGE reranking on frozen queries."""

import argparse
import json
import os
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from eval_ablation import embedding_precision, verify_index
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, write_json

DIRECTORY = ROOT / "data" / "eval" / "independent_retrieval"
QUERY_FILE = DIRECTORY / "queries.json"
LABEL_FILE = DIRECTORY / "evidence_labels.json"
RANKING_FILE = DIRECTORY / "rankings.json"
RESULT_FILE = DIRECTORY / "results.json"
AUDIT_FILE = DIRECTORY / "unseen_overlap_audit.json"
METHODS = ("online_v1", "hybrid", "hybrid_rerank")
GROUPS = ("student_rewrite", "unseen")
RERANK_MODEL = ROOT / "models" / "bge-reranker-base"
RERANK_REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
CANDIDATE_COUNT = 20
RERANK_COUNT = 10
RERANK_DOC_CHARS = 200
RRF_K = 60


def load_inputs():
    query_bytes = QUERY_FILE.read_bytes()
    benchmark = json.loads(query_bytes)
    corpus_bytes, corpus = load_corpus()
    corpus_hash = digest(corpus_bytes)
    if corpus_hash != benchmark["corpus_sha256"]:
        raise ValueError("The frozen benchmark requires a different corpus snapshot.")
    docs = {f"doc-{i:06d}": row for i, row in enumerate(corpus)}
    items = benchmark["items"]
    if dict(Counter(row["group"] for row in items)) != dict.fromkeys(GROUPS, 30):
        raise ValueError("Expected exactly 30 student rewrites and 30 unseen questions.")
    if len({row["id"] for row in items}) != 60 or len({row["query"] for row in items}) != 60:
        raise ValueError("Each query and query ID must be unique.")
    anchors = [row["anchor_id"] for row in items if row["group"] == "student_rewrite"]
    if len(set(anchors)) != 30 or any(docs.get(key, {}).get("type") != "question" for key in anchors):
        raise ValueError("The rewrite anchors must be distinct corpus questions.")
    return items, corpus, docs, {"query_sha256": digest(query_bytes), "corpus_sha256": corpus_hash}


def verify_unseen(items, corpus, hashes):
    unseen = [{"id": row["id"], "stem": row["query"]} for row in items if row["group"] == "unseen"]
    rows = nearest_matches(unseen, corpus)
    write_json(AUDIT_FILE, {**hashes, "items": rows})
    if not all(row["accepted"] for row in rows):
        raise ValueError("Unseen query overlaps the corpus under the benchmark's duplicate check.")


def reciprocal_rank_fusion(rankings, limit=CANDIDATE_COUNT):
    scores = {}
    for ranking in rankings:
        for i, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + i)
    return sorted(scores, key=lambda key: (-scores[key], key))[:limit]


def retrieve(items, corpus, docs, hashes):
    index_dir = Path(os.environ.get("CHROMA_DIR", ""))
    manifest_file = index_dir / "evaluation_manifest.json"
    if not index_dir.resolve().is_relative_to((ROOT / "data" / "processed").resolve()) or not manifest_file.is_file():
        raise ValueError("CHROMA_DIR must point to the previous evaluated index under data/processed.")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("corpus_sha256") != hashes["corpus_sha256"]:
        raise ValueError("The Chroma index manifest has a different corpus digest.")
    if not (RERANK_MODEL / "model.safetensors").is_file():
        raise ValueError("The pinned BGE reranker weights are missing.")
    sys.path.insert(0, str(ROOT))
    from config import EMBEDDING_DEVICE, TOP_K
    from src.rag.retriever import Retriever
    import jieba
    import numpy as np
    from rank_bm25 import BM25Okapi
    from sentence_transformers import CrossEncoder

    desired_precision = "bfloat16_autocast" if EMBEDDING_DEVICE.startswith("cuda") else "float32"
    if manifest.get("embedding_precision") != desired_precision:
        raise ValueError("Use the same embedding precision as the stored index.")

    retriever = Retriever()
    verify_index(retriever.col, corpus)
    jieba.dt.tmp_dir = str(ROOT / ".cache")
    (ROOT / ".cache").mkdir(exist_ok=True)
    doc_ids = list(docs)
    print(f"Verified {len(doc_ids)} index documents. Building BM25.", flush=True)
    bm25 = BM25Okapi([list(jieba.cut(docs[key]["text"])) for key in doc_ids])
    outputs = []
    with embedding_precision(EMBEDDING_DEVICE):
        retriever.search("高中数学公式")
        for row in items:
            query = row["query"]
            started = perf_counter()
            v1 = [chunk["id"] for chunk in retriever.search(query)]
            v1_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            embedding = retriever.model.encode([query], normalize_embeddings=True).tolist()
            dense = retriever.col.query(query_embeddings=embedding, n_results=CANDIDATE_COUNT)["ids"][0]
            sparse_scores = bm25.get_scores(list(jieba.cut(query)))
            sparse = [doc_ids[i] for i in np.argsort(-sparse_scores, kind="stable")[:CANDIDATE_COUNT]]
            hybrid = reciprocal_rank_fusion((dense, sparse))
            outputs.append({
                "id": row["id"],
                "group": row["group"],
                "rankings": {"online_v1": v1, "hybrid": hybrid},
                "candidate_rankings": {"dense": dense, "bm25": sparse},
                "latency_ms": {"online_v1": round(v1_ms, 3), "hybrid": round((perf_counter() - started) * 1000, 3)},
            })
    retriever.model.to("cpu")
    del retriever
    if EMBEDDING_DEVICE.startswith("cuda"):
        import torch
        torch.cuda.empty_cache()

    print(f"Ranking {len(outputs)} queries with the cross-encoder.", flush=True)
    cross_encoder = CrossEncoder(str(RERANK_MODEL), device=EMBEDDING_DEVICE)
    with embedding_precision(EMBEDDING_DEVICE):
        cross_encoder.predict([("示例问题", "示例文档")], show_progress_bar=False)
        for row, result in zip(items, outputs, strict=True):
            hybrid = result["rankings"]["hybrid"]
            front, tail = hybrid[:RERANK_COUNT], hybrid[RERANK_COUNT:]
            pairs = [(row["query"], docs[key]["text"][:RERANK_DOC_CHARS]) for key in front]
            started = perf_counter()
            rerank_scores = cross_encoder.predict(pairs, batch_size=8, show_progress_bar=False)
            order = sorted(range(len(front)), key=lambda i: (-float(rerank_scores[i]), i))
            result["rankings"]["hybrid_rerank"] = [front[i] for i in order] + tail
            result["latency_ms"]["hybrid_rerank"] = round(
                result["latency_ms"]["hybrid"] + (perf_counter() - started) * 1000, 3
            )
    settings = {
        "index_size": len(docs),
        "embedding_device": EMBEDDING_DEVICE,
        "embedding_precision": desired_precision,
        "online_v1": {"knowledge_first": 3, "global_top_k": TOP_K},
        "candidate_count_per_lane": CANDIDATE_COUNT,
        "rrf_k": RRF_K,
        "rerank_count": RERANK_COUNT,
        "rerank_doc_chars": RERANK_DOC_CHARS,
        "reranker": "BAAI/bge-reranker-base",
        "reranker_revision": RERANK_REVISION,
        "versions": {name: version(name) for name in ("chromadb", "sentence-transformers", "torch", "jieba", "rank-bm25")},
    }
    write_json(RANKING_FILE, {**hashes, "settings": settings, "items": outputs})
    print(f"Saved rankings for {len(outputs)} queries to {RANKING_FILE}.")


def best_rank(ranking, accepted):
    return next((i for i, doc in enumerate(ranking, 1) if doc in accepted), None)


def diagnostic(gold, rankings, candidates):
    if not gold:
        return "no_verified_evidence"
    hybrid_rank = best_rank(rankings["hybrid"], gold)
    final_rank = best_rank(rankings["hybrid_rerank"], gold)
    v1_rank = best_rank(rankings["online_v1"], gold)
    if final_rank and final_rank <= 5:
        if hybrid_rank and hybrid_rank > 5:
            return "rerank_promoted"
        if v1_rank is None or v1_rank > 5:
            return "hybrid_recovered"
        return "all_top5"
    if hybrid_rank and hybrid_rank <= 5:
        return "rerank_demoted"
    if hybrid_rank:
        return "hybrid_ranking"
    if any(best_rank(pool, gold) is not None for pool in candidates.values()):
        return "fusion_dropped"
    return "candidate_miss"


def metrics(rows, method):
    trial = [row for row in rows if row["evidence_ids"]]
    ranks = [row["ranks"][method] for row in trial]
    n = len(ranks)
    return {
        "queries": len(rows),
        "rated_queries": n,
        "unverified_queries": len(rows) - n,
        "hit_at_1": sum(rank == 1 for rank in ranks),
        "hit_at_5": sum(rank is not None and rank <= 5 for rank in ranks),
        "hit_at_8": sum(rank is not None and rank <= 8 for rank in ranks),
        "mrr_at_5": mean(1 / rank if rank and rank <= 5 else 0.0 for rank in ranks) if n else None,
        "median_latency_ms": round(median(row["latency_ms"][method] for row in rows), 3),
    }


def score(items, docs, hashes):
    labels_raw = LABEL_FILE.read_bytes()
    labels = json.loads(labels_raw)
    ranking_result = json.loads(RANKING_FILE.read_text(encoding="utf-8"))
    if any(data.get(key) != val for data in (labels, ranking_result) for key, val in hashes.items()):
        raise ValueError("Ranking results and evidence labels must match the frozen query and corpus digests.")
    labeled = {row["id"]: row for row in labels["items"]}
    retrieved = {row["id"]: row for row in ranking_result["items"]}
    expected = {row["id"] for row in items}
    if labeled.keys() != expected or retrieved.keys() != expected or len(labels["items"]) != len(items) or len(ranking_result["items"]) != len(items):
        raise ValueError("Expected one evidence record and one ranking record per query.")

    rows = []
    for query in items:
        label = labeled[query["id"]]
        result = retrieved[query["id"]]
        evidence = label["evidence_ids"]
        rankings = result["rankings"]
        if query["group"] == "student_rewrite" and query["anchor_id"] not in evidence:
            raise ValueError(f"Missing original evidence: {query['id']}")
        if len(evidence) != len(set(evidence)) or any(key not in docs for key in evidence):
            raise ValueError(f"Invalid evidence IDs for {query['id']}")
        if set(rankings) != set(METHODS) or any(
            len(rank) != len(set(rank)) or any(doc not in docs for doc in rank) for rank in rankings.values()
        ):
            raise ValueError(f"Invalid ranking for {query['id']}")
        if set(rankings["hybrid"]) != set(rankings["hybrid_rerank"]) or (
            rankings["hybrid"][RERANK_COUNT:] != rankings["hybrid_rerank"][RERANK_COUNT:]
        ):
            raise ValueError(f"Reranking must preserve the candidate set and tail: {query['id']}")
        candidates = result["candidate_rankings"]
        if query["group"] != result["group"]:
            raise ValueError(f"Mismatched group: {query['id']}")
        gold = set(evidence)
        rows.append({
            "id": query["id"],
            "group": query["group"],
            "topic": query["topic"],
            "evidence_ids": evidence,
            "label_notes": label["note"],
            "coverage_review": label["coverage_review"],
            "ranks": {method: best_rank(rank, gold) for method, rank in rankings.items()},
            "candidate_ranks": {method: best_rank(rank, gold) for method, rank in candidates.items()},
            "diagnosis": diagnostic(gold, rankings, candidates),
            "latency_ms": result["latency_ms"],
        })
    summary = {
        group: {method: metrics([r for r in rows if group == "all" or r["group"] == group], method) for method in METHODS}
        for group in (*GROUPS, "all")
    }
    write_json(RESULT_FILE, {
        **hashes,
        "label_sha256": digest(labels_raw),
        "settings": ranking_result["settings"],
        "summary": summary,
        "diagnosis_counts": dict(Counter(row["diagnosis"] for row in rows)),
        "coverage_review_counts": dict(Counter(row["coverage_review"] for row in rows)),
        "items": rows,
    })
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("retrieve", "score"))
    args = parser.parse_args()
    items, corpus, docs, hashes = load_inputs()
    if args.stage == "retrieve":
        verify_unseen(items, corpus, hashes)
        retrieve(items, corpus, docs, hashes)
    else:
        score(items, docs, hashes)


if __name__ == "__main__":
    main()
