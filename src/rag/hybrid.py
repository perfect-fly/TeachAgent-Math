"""BM25 and dense retrieval, followed by reranking and gated deep candidates."""

from math import isfinite

import jieba
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from config import BASE_DIR, EMBEDDING_DEVICE

SHALLOW_DEPTH = 20
DEEP_DEPTH = 50
RERANK_COUNT = 10
VISIBLE_COUNT = 8
RRF_K = 60
RERANK_DOC_CHARS = 200
DEEP_PROPOSALS = 2
REPLACEMENT_MARGIN = 1.0


def reciprocal_rank_fusion(dense, sparse):
    scores = {}
    for lane in (dense, sparse):
        for rank, doc_id in enumerate(lane, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:SHALLOW_DEPTH]


def rerank_with_backfill(shallow, proposals, scores):
    ranked = sorted(shallow, key=scores.get, reverse=True)
    for doc_id in sorted(proposals, key=scores.get, reverse=True):
        if len(ranked) < VISIBLE_COUNT or scores[doc_id] - scores[ranked[VISIBLE_COUNT - 1]] > REPLACEMENT_MARGIN:
            ranked[-1] = doc_id
            ranked.sort(key=scores.get, reverse=True)
    return ranked


class HybridSearch:
    def __init__(self, collection):
        model_path = BASE_DIR / "models" / "bge-reranker-base"
        if not any((model_path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")):
            raise FileNotFoundError("混合检索需要 models/bge-reranker-base 下的本地重排模型。")

        self.collection = collection
        self.documents = {}
        self.metadata = {}
        for offset in range(0, collection.count(), 512):
            page = collection.get(limit=512, offset=offset, include=["documents", "metadatas"])
            for key, text, metadata in zip(page["ids"], page["documents"], page["metadatas"], strict=True):
                self.documents[key] = text or ""
                self.metadata[key] = metadata or {}
        self.doc_ids = sorted(self.documents)
        cache_dir = BASE_DIR / ".cache"
        cache_dir.mkdir(exist_ok=True)
        self.tokenizer = jieba.Tokenizer()
        self.tokenizer.tmp_dir = str(cache_dir)
        self.bm25 = BM25Okapi([list(self.tokenizer.cut(self.documents[key])) for key in self.doc_ids]) if self.doc_ids else None
        self.reranker = CrossEncoder(
            str(model_path), device=EMBEDDING_DEVICE, local_files_only=True, activation_fn=torch.nn.Identity(),
        ) if self.doc_ids else None

    def search(self, query, embedding, top_k):
        if not self.doc_ids or top_k <= 0:
            return []
        shallow_depth = min(len(self.doc_ids), SHALLOW_DEPTH)
        deep_depth = min(len(self.doc_ids), DEEP_DEPTH)
        sparse_scores = self.bm25.get_scores(list(self.tokenizer.cut(query)))
        sparse = [self.doc_ids[i] for i in np.argsort(-sparse_scores, kind="stable")[:deep_depth]]
        shallow = self.collection.query(query_embeddings=embedding, n_results=shallow_depth, include=["distances"])
        deep = self.collection.query(query_embeddings=embedding, n_results=deep_depth, include=["distances"])
        fused = reciprocal_rank_fusion(shallow["ids"][0], sparse[:shallow_depth])
        window = fused[:RERANK_COUNT]
        deep_fused = reciprocal_rank_fusion(deep["ids"][0], sparse)
        proposals = [key for key in deep_fused if key not in window][:DEEP_PROPOSALS]

        scores = {}
        for keys in (window, proposals):
            if keys:
                pairs = [(query, self.documents[key][:RERANK_DOC_CHARS]) for key in keys]
                values = self.reranker.predict(pairs, batch_size=8, show_progress_bar=False)
                scores.update(zip(keys, map(float, values), strict=True))
        if not all(map(isfinite, scores.values())):
            raise RuntimeError("重排模型返回了无效分数。")

        ranked = rerank_with_backfill(window, proposals, scores)
        ranked.extend(key for key in fused if key not in ranked)
        distances = dict(zip(deep["ids"][0], deep["distances"][0], strict=True))
        distances.update(zip(shallow["ids"][0], shallow["distances"][0], strict=True))
        return [
            {**{k: self.metadata[key].get(k, "") for k in ("type", "source", "year", "exam", "qtype")},
             "id": key, "text": self.documents[key], "distance": distances.get(key)}
            for key in ranked[:min(top_k, SHALLOW_DEPTH)]
        ]
