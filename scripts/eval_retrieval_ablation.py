"""检索组件消融：dense → hybrid(BM25+RRF) → +rerank。

语料直接从 ChromaDB 读取（保证 BM25 与 dense 的 ID 一致）；query embedding 缓存到 .npy。
用法：python scripts/eval_retrieval_ablation.py [N=500]
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import chromadb  # noqa: E402
import jieba  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402
from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: E402

from config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_DEVICE, EMBEDDING_MODEL  # noqa: E402

LOCAL = BASE / "models" / "bge-m3"
MODEL_PATH = str(LOCAL) if (LOCAL / "config.json").exists() else EMBEDDING_MODEL
RERANKER = BASE / "models" / "bge-reranker-base"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
random.seed(42)


def rrf(id_lists, k, rrf_k=60):
    score = {}
    for lst in id_lists:
        for rank, id_ in enumerate(lst, 1):
            score[id_] = score.get(id_, 0.0) + 1.0 / (rrf_k + rank)
    return [id_ for id_, _ in sorted(score.items(), key=lambda x: -x[1])][:k]


def hit_rank(doc_ids, gold_question, id2text):
    sub = gold_question[:50]
    for i, did in enumerate(doc_ids):
        if sub and sub in (id2text.get(did) or ""):
            return i + 1
    return None


def metrics(ranks):
    n = len(ranks)
    r1 = sum(1 for r in ranks if r == 1) / n
    r5 = sum(1 for r in ranks if r and r <= 5) / n
    r10 = sum(1 for r in ranks if r and r <= 10) / n
    mrr = sum(1.0 / r for r in ranks if r) / n
    return r1, r5, r10, mrr


def main():
    # 1) 语料 = ChromaDB（12,584 条）
    col = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME)
    data = col.get(include=["documents", "metadatas"])
    c_ids = data["ids"]
    c_texts = data["documents"]
    id2text = dict(zip(c_ids, c_texts))
    print(f"corpus (from Chroma) = {len(c_ids)}", flush=True)

    # 2) query 抽样（documents.jsonl 里带 question 字段）
    qs = []
    for line in (BASE / "data" / "processed" / "documents.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        if d.get("type") == "question" and d.get("question"):
            qs.append(d)
    sample = random.sample(qs, min(N, len(qs)))
    q_texts = [d["question"][:200] for d in sample]
    print(f"questions = {len(sample)}", flush=True)

    # 3) BM25
    t0 = time.time()
    bm25 = BM25Okapi([list(jieba.cut(t)) for t in c_texts])
    print(f"bm25 built in {time.time() - t0:.1f}s", flush=True)

    # 4) dense（缓存 embedding）
    model = SentenceTransformer(MODEL_PATH, device=EMBEDDING_DEVICE)
    model.max_seq_length = 128
    cache = BASE / "data" / "eval" / f"q_emb_{len(sample)}.npy"
    if cache.exists():
        q_emb = np.load(cache)
        print(f"loaded cached embeddings: {cache.name}", flush=True)
    else:
        t0 = time.time()
        q_emb = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
        np.save(cache, q_emb)
        print(f"encode done in {time.time() - t0:.1f}s (cached)", flush=True)

    K = 20
    t0 = time.time()
    dense_ids = col.query(query_embeddings=q_emb.tolist(), n_results=K)["ids"]
    print(f"dense query done in {time.time() - t0:.1f}s", flush=True)

    bm25_ids = []
    for q in q_texts:
        scores = bm25.get_scores(list(jieba.cut(q)))
        idx = np.argsort(scores)[::-1][:K]
        bm25_ids.append([c_ids[j] for j in idx])

    configs = {"dense": dense_ids}
    configs["hybrid"] = [rrf([dense_ids[i], bm25_ids[i]], K) for i in range(len(sample))]

    if (RERANKER / "config.json").exists():
        print("loading reranker ...", flush=True)
        reranker = CrossEncoder(str(RERANKER), device=EMBEDDING_DEVICE)
        RERANK_K, DOC_CHARS = 10, 200  # CPU 上控制重排成本
        t0 = time.time()
        all_pairs = []
        for i, q in enumerate(q_texts):
            for did in configs["hybrid"][i][:RERANK_K]:
                all_pairs.append((q, (id2text.get(did) or "")[:DOC_CHARS]))
        scores = reranker.predict(all_pairs, batch_size=32, show_progress_bar=True)
        reranked, pos = [], 0
        for i in range(len(sample)):
            lst = configs["hybrid"][i][:RERANK_K]
            sc = scores[pos:pos + len(lst)]
            pos += len(lst)
            order = np.argsort(sc)[::-1]
            reranked.append([lst[j] for j in order])
        configs["hybrid+rerank"] = reranked
        print(f"rerank done in {time.time() - t0:.1f}s", flush=True)
    else:
        print("skip rerank: 模型未下载", flush=True)

    print("\n=== 检索组件消融 ===", flush=True)
    summary = {}
    for name, ids_list in configs.items():
        ranks = [hit_rank(ids_list[i], sample[i]["question"], id2text) for i in range(len(sample))]
        r1, r5, r10, mrr = metrics(ranks)
        summary[name] = {"n": len(sample), "Recall@1": r1, "Recall@5": r5, "Recall@10": r10, "MRR": mrr}
        print(f"[{name:14s}] R@1={r1:.4f}  R@5={r5:.4f}  R@10={r10:.4f}  MRR={mrr:.4f}", flush=True)

    out = BASE / "data" / "eval" / "retrieval_ablation.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved:", out, flush=True)


if __name__ == "__main__":
    main()
