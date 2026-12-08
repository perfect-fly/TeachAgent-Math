"""Load the frozen benchmark and check it against the exact v1 corpus snapshot."""

import hashlib
import json
import re
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval" / "independent_v1_1"
QUESTION_PATH = EVAL_DIR / "questions.json"
ARCHIVE = ROOT / "cloud_deploy" / "project_bundle.zip"
CORPUS_MEMBER = "data/processed/documents.jsonl"
INDEX_INPUT = ROOT / CORPUS_MEMBER
CHOICES = "ABCD"
NEAR_THRESHOLD = 0.62


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_benchmark(path=QUESTION_PATH):
    raw = path.read_bytes()
    benchmark = json.loads(raw)
    items = benchmark.get("items", [])
    if not items:
        raise ValueError("Empty benchmark.")
    ids = set()
    stems = set()
    for item in items:
        qid, stem = item["id"], item["stem"]
        options = item["choices"]
        normalized, _ = normalize(stem)
        if not qid or qid in ids or not normalized or normalized in stems:
            raise ValueError(f"Duplicate or empty question ID/stem: {qid}")
        if set(options) != set(CHOICES) or len(set(options.values())) != 4:
            raise ValueError(f"Invalid options: {qid}")
        if item["answer"] not in options or not item["explanation"].strip():
            raise ValueError(f"Missing or invalid gold answer: {qid}")
        ids.add(qid)
        stems.add(normalized)
    return benchmark, digest(raw)


def load_corpus(path=None):
    if path is None:
        with ZipFile(ARCHIVE) as archive:
            raw = archive.read(CORPUS_MEMBER)
    else:
        raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not any(doc.get("type") == "question" and doc.get("question") for doc in rows):
        raise ValueError("No questions in the v1 corpus.")
    return raw, rows


def normalize(text):
    """Compare stems independently of formatting, options, and numeric substitutions."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.split(r"(?m)(?:^|\s)[(]?[a-d][.、:)．]\s*", text, maxsplit=1)[0]
    text = text.translate(str.maketrans({"−": "-", "–": "-", "×": "*", "·": "*"}))
    text = re.sub(r"\\(?:left|right|qquad|quad)\b", "", text)
    exact = re.sub(r"[^a-z0-9\u3400-\u9fffπ√αβθ+\-*/=<>≤≥.]", "", text).strip(".")
    shape = re.sub(r"\d+(?:\.\d+)?", "#", exact)
    return exact, shape


def shingles(text):
    size = min(3, len(text))
    return {text[i:i + size] for i in range(len(text) - size + 1)} if size else set()


def dice(left, right):
    return 2 * len(left & right) / (len(left) + len(right)) if left and right else 0.0


def nearest_matches(items, corpus):
    corpus_stems = []
    for index, doc in enumerate(corpus):
        if doc.get("type") != "question" or not doc.get("question"):
            continue
        exact, shape = normalize(doc["question"])
        corpus_stems.append((index, exact, shape, shingles(exact), shingles(shape)))

    results = []
    for item in items:
        exact, shape = normalize(item["stem"])
        exact_grams, shape_grams = shingles(exact), shingles(shape)
        matches = []
        for index, candidate, candidate_shape, candidate_grams, candidate_shape_grams in corpus_stems:
            if exact == candidate:
                kind, score = "exact", 1.0
            elif shape == candidate_shape:
                kind, score = "numeric_variant", 1.0
            else:
                kind = "text_similarity"
                score = max(dice(exact_grams, candidate_grams), dice(shape_grams, candidate_shape_grams))
            matches.append((score, index, kind))
        top = sorted(matches, key=lambda m: (-m[0], m[1]))[:3]
        results.append({
            "question_id": item["id"],
            "accepted": bool(top) and top[0][0] < NEAR_THRESHOLD,
            "nearest": [
                {
                    "score": round(score, 5),
                    "kind": kind,
                    "corpus_row": index,
                    "source_id": corpus[index].get("id"),
                    "source": corpus[index].get("source"),
                    "stem": corpus[index]["question"][:500],
                }
                for score, index, kind in top
            ],
        })
    return results


def audit(benchmark, benchmark_sha, corpus_raw, corpus):
    rows = nearest_matches(benchmark["items"], corpus)
    return {
        "benchmark_id": benchmark["benchmark_id"],
        "benchmark_sha256": benchmark_sha,
        "corpus_sha256": digest(corpus_raw),
        "corpus_counts": dict(Counter(doc.get("type", "unknown") for doc in corpus)),
        "method": "NFKC + option removal; exact/number-masked stems; max character trigram Dice",
        "near_threshold": NEAR_THRESHOLD,
        "accepted": sum(row["accepted"] for row in rows),
        "rejected": sum(not row["accepted"] for row in rows),
        "questions": rows,
    }


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as output:
        tmp = Path(output.name)
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
