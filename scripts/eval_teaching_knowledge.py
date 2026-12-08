"""Append curated knowledge to a copy of the v1 index and replay the teaching set."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from eval_ablation import embedding_precision, verify_index
from eval_teaching_retrieval import QUERIES, RESULTS, compare
from independent_eval_data import NEAR_THRESHOLD, ROOT, dice, digest, load_corpus, nearest_matches, normalize, shingles, write_json

OUT = ROOT / "data" / "eval" / "teaching_knowledge"
PROCESSED = ROOT / "data" / "processed"
ORIGINAL_INDEX = "independent_v1_1_chroma_ascii"
SUPPLEMENTED_INDEX = "teaching_knowledge_chroma_ascii"
SUPPLEMENTS = ("variance-update.md", "bayes-source.md")
BENCHMARKS = (
    "independent_v1_1/questions.json", "independent_retrieval/queries.json",
    "retrieval_followup/development.json", "teaching_retrieval/queries.json",
)
TARGETS = {"TEACH-07": "bayes-source.md", "TEACH-08": "variance-update.md"}
EMBEDDING_PRECISION = "bfloat16_autocast"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_knowledge(base_size):
    docs, refs, examples = [], [], []
    for i, name in enumerate(SUPPLEMENTS, base_size):
        path = ROOT / "data" / "knowledge" / name
        raw = path.read_bytes()
        title, body = raw.decode("utf-8").replace("\r\n", "\n").split("\n", 1)
        title = title.removeprefix("# ").strip()
        _, example = body.split("## 例题\n", 1)
        example, _ = example.split("## 例题解答", 1)
        doc_id = f"doc-{i:06d}"
        docs.append({
            "type": "knowledge", "source": f"TeachAgent-Math/知识补充/{title}", "year": "", "exam": "", "qtype": "知识点", "qno": "",
            "text": f"【知识点】{title}\n\n{body.strip()}",
        })
        refs.append({"id": doc_id, "file": name, "source_sha256": digest(raw), "title": title})
        examples.append({"id": doc_id, "stem": example.strip()})
    return docs, refs, examples


def audit_examples(examples, base, hashes):
    corpus_matches = nearest_matches(examples, base)
    benchmark_matches = {}
    for filename in BENCHMARKS:
        records = read_json(ROOT / "data" / "eval" / filename)["items"]
        stems = [(r["id"], normalize(r.get("stem") or r["query"])) for r in records]
        matches = []
        for ex in examples:
            exact, shape = normalize(ex["stem"])
            exact_grams, shape_grams = shingles(exact), shingles(shape)
            similarity, key = max(
                (max(dice(exact_grams, shingles(other)), dice(shape_grams, shingles(other_shape))), qid)
                for qid, (other, other_shape) in stems
            )
            matches.append({"id": ex["id"], "closest_question_id": key, "similarity": round(similarity, 5),
                            "accepted": similarity < NEAR_THRESHOLD})
        benchmark_matches[filename] = matches
    write_json(OUT / "overlap_audit.json", {
        **hashes, "threshold": NEAR_THRESHOLD, "corpus": corpus_matches, "frozen_and_development": benchmark_matches,
    })
    if not all(row["accepted"] for row in corpus_matches + [m for group in benchmark_matches.values() for m in group]):
        raise ValueError("A worked example resembles a corpus or benchmark question too closely.")


def build_index(path, base, supplements, refs, original_manifest, manifest):
    import chromadb
    from sentence_transformers import SentenceTransformer

    from config import COLLECTION_NAME, EMBEDDING_DEVICE
    from src.rag.retriever import MODEL_PATH

    source = path.with_name(ORIGINAL_INDEX)
    if read_json(source / "evaluation_manifest.json") != original_manifest:
        raise ValueError("Original index does not match the archived corpus and precision.")
    if not EMBEDDING_DEVICE.startswith("cuda"):
        raise ValueError("The archived index was built with CUDA bfloat16 autocast.")
    if not path.exists():
        shutil.copytree(source, path)
    if read_json(path / "evaluation_manifest.json") not in (original_manifest, manifest):
        raise ValueError("The selected destination already contains a different index snapshot.")

    index = chromadb.PersistentClient(path=str(path)).get_collection(COLLECTION_NAME)
    combined = base + supplements
    if index.count() == len(base):
        verify_index(index, base)
        model = SentenceTransformer(MODEL_PATH, device=EMBEDDING_DEVICE)
        texts = [row["text"] for row in supplements]
        with embedding_precision(EMBEDDING_DEVICE):
            embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()
        index.add(
            ids=[row["id"] for row in refs], documents=texts, embeddings=embeddings,
            metadatas=[{k: v for k, v in row.items() if k != "text"} for row in supplements],
        )
    verify_index(index, combined)
    write_json(path / "evaluation_manifest.json", manifest)
    print(f"Verified {len(base)} unchanged entries and {len(supplements)} added entries.", flush=True)


def evidence_comparison(original, supplemented, refs):
    if supplemented["model_returned"] != original["model_returned"]:
        raise ValueError("Original and supplemented runs resolved to different models.")
    settings = {key: value for key, value in original["settings"].items() if key != "corpus_sha256"}
    if any(supplemented["settings"].get(key) != value for key, value in settings.items()):
        raise ValueError("The two runs must differ only by the knowledge index.")
    additions = {r["file"]: r["id"] for r in refs}
    rows = {}
    for qid, replies in supplemented["items"].items():
        old, new = original["items"][qid]["hybrid"], replies["hybrid"]
        retrieved = new["retrieved_evidence_ids"]
        cited = [c["id"] for c in new["citations"]]
        target = additions[TARGETS[qid]] if qid in TARGETS else None
        rows[qid] = {
            "target_evidence_id": target,
            "new_evidence_ranks": {doc: retrieved.index(doc) + 1 for doc in additions.values() if doc in retrieved},
            "new_evidence_cited": [doc for doc in cited if doc in additions.values()],
            "before_retrieved": old["retrieved_evidence_ids"], "after_retrieved": retrieved,
            "before_cited": [c["id"] for c in old["citations"]], "after_cited": cited,
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "build", "retest"))
    parser.add_argument("--index-dir", type=Path, default=PROCESSED / SUPPLEMENTED_INDEX)
    args = parser.parse_args()
    base_raw, base = load_corpus()
    supplements, refs, examples = load_knowledge(len(base))
    query_raw = QUERIES.read_bytes()
    benchmark = json.loads(query_raw)
    base_sha = digest(base_raw)
    if base_sha != benchmark["corpus_sha256"]:
        raise ValueError("Teaching questions reference a different archived corpus.")
    additions_raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in supplements).encode("utf-8")
    new_sha = digest(base_raw + (b"" if base_raw.endswith(b"\n") else b"\n") + additions_raw)
    hashes = {"query_sha256": digest(query_raw), "base_corpus_sha256": base_sha, "corpus_sha256": new_sha}
    audit_examples(examples, base, hashes)
    write_json(OUT / "knowledge_manifest.json", {**hashes, "base_size": len(base), "added": refs})
    if args.stage == "audit":
        return
    if args.index_dir.resolve() != (PROCESSED / SUPPLEMENTED_INDEX).resolve():
        raise ValueError("Use the designated separate supplementary index under data/processed.")

    sys.path.insert(0, str(ROOT))
    os.environ["CHROMA_DIR"] = str(args.index_dir)
    manifest = {"corpus_sha256": new_sha, "embedding_precision": EMBEDDING_PRECISION}
    if args.stage == "build":
        original_manifest = {"corpus_sha256": base_sha, "embedding_precision": EMBEDDING_PRECISION}
        build_index(args.index_dir, base, supplements, refs, original_manifest, manifest)
        return

    original = read_json(RESULTS)
    if original["settings"].get("query_sha256") != hashes["query_sha256"] or original["settings"].get("corpus_sha256") != base_sha:
        raise ValueError("Original responses are for a different question set or archive.")
    new = compare(benchmark, base + supplements, hashes, modes=("hybrid",), result_path=OUT / "responses.json")
    write_json(OUT / "evidence_comparison.json", {**hashes, "items": evidence_comparison(original, new, refs)})


if __name__ == "__main__":
    main()
