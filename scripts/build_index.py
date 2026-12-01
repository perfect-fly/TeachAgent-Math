"""构建向量库：data/processed/documents.jsonl -> ChromaDB（BGE-M3 全量编码）

用法：
    python scripts/build_index.py

注意：
- 默认 CPU（本机 GPU 2GB 跑不动 BGE-M3）
- 首次运行会从 hf-mirror 下载 BGE-M3（约 2.2GB）
"""
import json
import os
import sys
import time

# 国内镜像（必须在导入 sentence_transformers 之前设置）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config import (  # noqa: E402
    PROCESSED_DIR,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    EMBEDDING_DEVICE,
)

BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))
ADD_BATCH = 1000

# 优先使用本地已下载的模型
_LOCAL = os.path.join(BASE_DIR, "models", "bge-m3")
MODEL_PATH = _LOCAL if os.path.exists(os.path.join(_LOCAL, "config.json")) else EMBEDDING_MODEL


def load_docs():
    path = PROCESSED_DIR / "documents.jsonl"
    if not path.exists():
        print(f"[error] 找不到 {path}，请先运行 scripts/prepare_data.py")
        sys.exit(1)
    docs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def main():
    docs = load_docs()
    print(f"[1/4] 载入文档：{len(docs)} 条")

    from sentence_transformers import SentenceTransformer
    import chromadb

    print(f"[2/4] 加载 Embedding 模型：{MODEL_PATH}（device={EMBEDDING_DEVICE}）")
    t0 = time.time()
    model = SentenceTransformer(MODEL_PATH, device=EMBEDDING_DEVICE)
    print(f"      模型加载完成（{time.time() - t0:.1f}s），维度={model.get_sentence_embedding_dimension()}")

    texts = [d["text"] for d in docs]
    print(f"[3/4] 全量编码 {len(texts)} 条（batch={BATCH_SIZE}，CPU）...")
    t0 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    print(f"      编码完成（{time.time() - t0:.1f}s）")

    print("[4/4] 写入 ChromaDB ...")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    col = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [f"doc-{i:06d}" for i in range(len(docs))]
    metadatas = []
    for d in docs:
        metadatas.append({
            "type": str(d.get("type", "")),
            "source": str(d.get("source", "")),
            "year": str(d.get("year", "")),
            "exam": str(d.get("exam", "")),
            "qtype": str(d.get("qtype", "")),
            "qno": str(d.get("qno", "")),
        })

    for i in range(0, len(docs), ADD_BATCH):
        j = min(i + ADD_BATCH, len(docs))
        col.add(
            ids=ids[i:j],
            embeddings=embeddings[i:j].tolist(),
            documents=texts[i:j],
            metadatas=metadatas[i:j],
        )
        print(f"      写入 {j}/{len(docs)}")

    print(f"[done] collection '{COLLECTION_NAME}' 共 {col.count()} 条，路径：{CHROMA_DIR}")


if __name__ == "__main__":
    main()
