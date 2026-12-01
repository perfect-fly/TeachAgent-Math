"""重建知识库：从 knowledge_raw.json 生成知识点文档，编码后写入 ChromaDB（替换旧 knowledge）。"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_DEVICE, EMBEDDING_MODEL  # noqa: E402


def build_docs():
    raw = json.loads((BASE / "data" / "processed" / "knowledge_raw.json").read_text(encoding="utf-8"))
    docs = []

    def add(text, source, qtype="知识点"):
        docs.append({
            "id": f"kp-{len(docs):04d}",
            "type": "knowledge",
            "text": text,
            "source": source,
            "year": "",
            "exam": "",
            "qtype": qtype,
            "qno": "",
        })

    for v in raw["juniorVolumes"] + raw["seniorVolumes"]:
        add(
            f"【知识点】{v['name']}\n简介：{v['intro']}\n主要内容：{'、'.join(v['main'])}"
            f"\n学习重点：{'；'.join(v['focus'])}\n能力要求：{'；'.join(v['ability'])}",
            f"math-atlas/{v['tag']}",
        )
    for p in raw["juniorPoints"] + raw["seniorPoints"]:
        add(f"【知识点】{p['t']}\n包含：{'、'.join(p['items'])}", f"math-atlas/知识清单/{p['t']}")
    for b in raw["bridges"]:
        add(
            f"【初高中衔接】{b['h']}\n" + " → ".join(n[0] for n in b["nodes"]) + f"\n说明：{b['note']}",
            f"math-atlas/衔接/{b['h']}",
            "衔接",
        )
    return docs


def main():
    docs = build_docs()
    print(f"knowledge docs: {len(docs)}", flush=True)
    out = BASE / "data" / "processed" / "knowledge_documents.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print("saved:", out, flush=True)

    import chromadb
    from sentence_transformers import SentenceTransformer

    local = BASE / "models" / "bge-m3"
    model_path = str(local) if (local / "config.json").exists() else EMBEDDING_MODEL
    model = SentenceTransformer(model_path, device=EMBEDDING_DEVICE)
    model.max_seq_length = 512
    texts = [d["text"] for d in docs]
    emb = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = client.get_collection(COLLECTION_NAME)
    try:
        col.delete(where={"type": "knowledge"})
        print("deleted old knowledge chunks", flush=True)
    except Exception as e:  # noqa: BLE001
        print("delete old knowledge skipped:", e, flush=True)

    col.add(
        ids=[d["id"] for d in docs],
        embeddings=emb.tolist(),
        documents=texts,
        metadatas=[{k: str(d.get(k, "")) for k in ("type", "source", "year", "exam", "qtype", "qno")} for d in docs],
    )
    print(f"collection count: {col.count()}", flush=True)


if __name__ == "__main__":
    main()
