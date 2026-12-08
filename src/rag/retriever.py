"""检索模块：BGE-M3 编码 + ChromaDB 稠密检索。"""
import os
from contextlib import nullcontext
from threading import Lock

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import chromadb  # noqa: E402
import torch  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from config import (  # noqa: E402
    BASE_DIR,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL,
    EMBEDDING_PRECISION,
    TOP_K,
)
from .exam_lookup import exam_references, find_exam_documents  # noqa: E402

_LOCAL_MODEL = BASE_DIR / "models" / "bge-m3"
MODEL_PATH = str(_LOCAL_MODEL) if (_LOCAL_MODEL / "config.json").exists() else EMBEDDING_MODEL


class Retriever:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.col = self.client.get_collection(COLLECTION_NAME)
        self.model = SentenceTransformer(MODEL_PATH, device=EMBEDDING_DEVICE)
        self._search_lock = Lock()
        self._hybrid = None

    @staticmethod
    def _to_chunks(res):
        out = []
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for i in range(len(ids)):
            md = metas[i] or {}
            out.append({
                "id": ids[i],
                "text": docs[i],
                "type": md.get("type", ""),
                "source": md.get("source", ""),
                "year": md.get("year", ""),
                "exam": md.get("exam", ""),
                "qtype": md.get("qtype", ""),
                "distance": dists[i] if i < len(dists) else None,
            })
        return out

    def search(self, query: str, top_k: int | None = None, *, strategy: str = "v1"):
        if strategy not in ("v1", "hybrid"):
            raise ValueError(f"Unknown retrieval strategy: {strategy}")
        if strategy == "hybrid" and (references := exam_references(query)):
            chunks = find_exam_documents(self.col, references)
            return chunks if top_k is None else chunks[:max(0, top_k)]
        use_bf16 = EMBEDDING_DEVICE.startswith("cuda") and EMBEDDING_PRECISION == "bfloat16_autocast"
        precision = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
        with self._search_lock, precision:
            emb = self.model.encode([query], normalize_embeddings=True).tolist()
            if strategy == "hybrid":
                from .hybrid import HybridSearch, VISIBLE_COUNT

                if self._hybrid is None:
                    self._hybrid = HybridSearch(self.col)
                return self._hybrid.search(query, emb, VISIBLE_COUNT if top_k is None else top_k)
            return self._search_v1(emb, TOP_K if top_k is None else top_k)

    def _search_v1(self, emb, top_k):
        # 1) 知识点优先（双路检索第一路）
        knowledge = []
        try:
            kres = self.col.query(query_embeddings=emb, n_results=3, where={"type": "knowledge"})
            knowledge = self._to_chunks(kres)
        except Exception:
            knowledge = []

        # 2) 常规检索（题目/全部）
        ares = self.col.query(query_embeddings=emb, n_results=top_k)
        others = self._to_chunks(ares)

        # 合并去重：知识点在前
        seen = set()
        merged = []
        for c in knowledge + others:
            if c["id"] in seen:
                continue
            seen.add(c["id"])
            merged.append(c)
        return merged
