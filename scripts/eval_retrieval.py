"""检索评测：从题库随机抽 N 道题（默认 2000），批量编码，算 Recall@1/5/10、MRR。

用法：python scripts/eval_retrieval.py [N]
"""
import json
import random
import sys
import time
from pathlib import Path

import torch

torch.set_num_threads(16)

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import chromadb  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_DEVICE, EMBEDDING_MODEL  # noqa: E402

LOCAL = BASE / "models" / "bge-m3"
MODEL_PATH = str(LOCAL) if (LOCAL / "config.json").exists() else EMBEDDING_MODEL


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    random.seed(42)
    docs = [json.loads(line) for line in (BASE / "data" / "processed" / "documents.jsonl").open(encoding="utf-8")]
    all_qs = [d for d in docs if d.get("type") == "question"]
    qs = random.sample(all_qs, min(N, len(all_qs)))
    n = len(qs)
    print(f"question pool: {len(all_qs)}, sampled: {n}", flush=True)

    model = SentenceTransformer(MODEL_PATH, device=EMBEDDING_DEVICE)
    model.max_seq_length = 128  # 查询很短，截断到 128 大幅提速
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = client.get_collection(COLLECTION_NAME)

    texts = [d["question"][:200] for d in qs]
    t0 = time.time()
    emb = model.encode(
        texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True
    )
    print(f"encode done in {time.time() - t0:.1f}s", flush=True)

    hit1 = hit5 = hit10 = 0
    mrr = 0.0
    src_hit5 = 0
    missing = 0
    QB = 256
    t0 = time.time()
    for i in range(0, n, QB):
        qe = emb[i:i + QB].tolist()
        res = col.query(query_embeddings=qe, n_results=10)
        for j in range(len(qe)):
            d = qs[i + j]
            docs_ = res["documents"][j] or []
            metas = res["metadatas"][j] or []
            qsub = d["question"][:50]
            rank = None
            for k in range(len(docs_)):
                if qsub and qsub in (docs_[k] or ""):
                    rank = k + 1
                    break
            if rank:
                if rank == 1:
                    hit1 += 1
                if rank <= 5:
                    hit5 += 1
                hit10 += 1
                mrr += 1.0 / rank
            else:
                missing += 1
            if any((m or {}).get("source") == d["source"] for m in metas):
                src_hit5 += 1
        if (i + QB) % 1024 < QB:
            print(f"  {min(i + QB, n)}/{n}", flush=True)

    print(f"[检索评测] n={n}（题库随机抽样）", flush=True)
    print(f"  Recall@1  = {hit1 / n:.4f}", flush=True)
    print(f"  Recall@5  = {hit5 / n:.4f}", flush=True)
    print(f"  Recall@10 = {hit10 / n:.4f}", flush=True)
    print(f"  MRR       = {mrr / n:.4f}", flush=True)
    print(f"  同来源命中@5 = {src_hit5 / n:.4f}", flush=True)
    print(f"  未命中(问题文本未出现) = {missing}", flush=True)
    print(f"  query时间 = {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
