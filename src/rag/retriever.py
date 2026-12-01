"""检索模块：BGE-M3 编码 + ChromaDB 稠密检索。"""
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import chromadb  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from config import (  # noqa: E402
    BASE_DIR,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL,
    TOP_K,
)

_LOCAL_MODEL = BASE_DIR / "models" / "bge-m3"
MODEL_PATH = str(_LOCAL_MODEL) if (_LOCAL_MODEL / "config.json").exists() else EMBEDDING_MODEL


class Retriever:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.col = self.client.get_collection(COLLECTION_NAME)
        self.model = SentenceTransformer(MODEL_PATH, device=EMBEDDING_DEVICE)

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

    def search(self, query: str, top_k: int = TOP_K):
        emb = self.model.encode([query], normalize_embeddings=True).tolist()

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
