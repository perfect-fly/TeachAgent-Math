"""Choose one retrieval challenger on development cases, then compare it on the fixed 60."""

import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path
from statistics import mean
from time import perf_counter

from eval_ablation import embedding_precision, verify_index
from eval_independent_retrieval import (
    GROUPS, LABEL_FILE, RANKING_FILE, RERANK_COUNT, RERANK_DOC_CHARS, RERANK_MODEL,
    best_rank, load_inputs, reciprocal_rank_fusion,
)
from independent_eval_data import NEAR_THRESHOLD, ROOT, dice, digest, nearest_matches, normalize, shingles, write_json

OUT = ROOT / "data" / "eval" / "retrieval_followup"
DEVELOPMENT = OUT / "development.json"
DEVELOPMENT_RESULTS = OUT / "development_results.json"
FINAL_RESULTS = OUT / "fixed60_results.json"
SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿˣ", "0123456789+-nx")
SUBSCRIPT = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
OPERATORS = str.maketrans({"−": "-", "–": "-", "×": "*", "·": "*", "≤": "<=", "≥": ">=", "′": "'", "√": "sqrt ",
                           "α": "alpha ", "β": "beta ", "θ": "theta ", "π": "pi "})
TERMS = {
    "一个或多个": "至少一个", "一回都没": "零次",
    "几率": "概率", "切线是平的": "切线斜率等于零", "一路上升": "单调递增", "一路下降": "单调递减",
    "顶到最高": "达到最大值", "不小于": "大于等于", "不超过": "小于等于", "刚好": "恰好",
    "是前一项的两倍": "等于前一项乘以2", "每次翻倍": "每次乘以2", "平方根": "sqrt",
}


@dataclass(frozen=True)
class Configuration:
    notation: bool = False
    terms: bool = False
    depth: int = 20
    reserve: int = 0
    solution_excerpt: bool = False


CONFIGS = {
    "baseline": Configuration(),
    "notation": Configuration(notation=True),
    "notation_terms": Configuration(notation=True, terms=True),
    "deeper": Configuration(depth=50),
    "lane_reserve": Configuration(reserve=3),
    "deeper_reserve": Configuration(depth=50, reserve=3),
    "solution_excerpt": Configuration(solution_excerpt=True),
}


def normalized_notation(text):
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿˣ]+", lambda m: "^" + m[0].translate(SUPERSCRIPT), text)
    text = re.sub(r"[₀₁₂₃₄₅₆₇₈₉]+", lambda m: "_" + m[0].translate(SUBSCRIPT), text)
    text = unicodedata.normalize("NFKC", text).translate(OPERATORS).lower()
    text = re.sub(r"\\(?:dfrac|tfrac|frac)\s*\{([-+]?\d+)\}\s*\{([-+]?\d+)\}", r"\1/\2", text)
    text = re.sub(r"\\(?:left|right|quad|qquad)\b|\\[()[\]]|\$", " ", text)
    text = re.sub(r"\\(?:mathrm|mathbf|boldsymbol)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(alpha|beta|theta|pi|sin|cos|tan|log|ln|sqrt)\b", r"\1 ", text)
    text = re.sub(r"\\(geqslant|geq|leqslant|leq|cdot|times)(?![a-z])",
                  lambda m: {"g": ">=", "l": "<=", "c": "*", "t": "*"}[m[1][0]], text)
    text = re.sub(r"\^\{([-+]?\w+)\}", r"^\1", text)
    text = re.sub(r"_(?:\{(\d+)\}|(\d+))", lambda m: " " + (m[1] or m[2]) + " ", text)
    return text


def normalized_terms(text):
    for phrase, replacement in TERMS.items():
        text = text.replace(phrase, replacement)
    return text


def candidate_ranking(dense, sparse, reserve):
    if reserve == 0:
        return reciprocal_rank_fusion((dense, sparse), limit=20)
    protected = set(dense[:reserve]) | set(sparse[:reserve])
    complete = reciprocal_rank_fusion((dense, sparse), limit=len(dense) + len(sparse))
    front = protected | set([doc for doc in complete if doc not in protected][:RERANK_COUNT - len(protected)])
    return [doc for doc in complete if doc in front] + [doc for doc in complete if doc not in front][:20 - RERANK_COUNT]


def reranker_text(text, use_solution):
    stem, marker, solution = text.partition("【解析】")
    if use_solution and marker and solution.strip():
        return f"{stem[:120]}\n【解析】{solution.strip()[:160]}"
    return text[:RERANK_DOC_CHARS]


def load_development(corpus, docs, hashes, fixed):
    raw = DEVELOPMENT.read_bytes()
    sheet = json.loads(raw)
    items = sheet["items"]
    if sheet["corpus_sha256"] != hashes["corpus_sha256"]:
        raise ValueError("Development set uses a different corpus.")
    if Counter(row["group"] for row in items) != dict.fromkeys(GROUPS, 10):
        raise ValueError("Expected ten examples per development group.")
    normalized_fixed = [(normalize(row["query"]), row["id"]) for row in fixed]
    known_fixed = {row["anchor_id"] for row in fixed if "anchor_id" in row}
    original_docs = {key: normalize(doc["question"])[0] for key, doc in docs.items() if doc.get("question")}
    gold = {}
    cross_set = []
    for row in items:
        exact, shape = normalize(row["query"])
        similarities = [(max(dice(shingles(exact), shingles(candidate)), dice(shingles(shape), shingles(form))), key)
                        for (candidate, form), key in normalized_fixed]
        highest, nearest = max(similarities)
        if highest >= NEAR_THRESHOLD:
            raise ValueError(f"Development question overlaps fixed 60: {row['id']} / {nearest}: {highest:.3f}")
        cross_set.append({"id": row["id"], "nearest_fixed_id": nearest, "similarity": round(highest, 5)})
        if row["group"] == "student_rewrite":
            anchor = row["anchor_id"]
            evidence = [key for key, text in original_docs.items() if text == original_docs[anchor]]
            if known_fixed.intersection(evidence):
                raise ValueError(f"Shared rewrite anchor with fixed 60: {row['id']}")
        else:
            evidence = row["evidence_ids"]
        if not evidence or any(key not in docs for key in evidence) or row["id"] in gold:
            raise ValueError(f"Invalid development ID or evidence: {row['id']}")
        gold[row["id"]] = evidence
    unseen = [{"id": row["id"], "stem": row["query"]} for row in items if row["group"] == "unseen"]
    corpus_audit = nearest_matches(unseen, corpus)
    if not all(item["accepted"] for item in corpus_audit):
        raise ValueError(f"Development new questions overlap corpus: {[row['question_id'] for row in corpus_audit if not row['accepted']]}")
    return items, gold, digest(raw), {"development_vs_fixed": cross_set, "development_unseen_vs_corpus": corpus_audit}


def retrieve(items, config_names, corpus, docs, hashes):
    import jieba
    import numpy as np
    from rank_bm25 import BM25Okapi
    from sentence_transformers import CrossEncoder

    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, EMBEDDING_DEVICE
    from src.rag.retriever import Retriever

    manifest = json.loads((CHROMA_DIR / "evaluation_manifest.json").read_text(encoding="utf-8"))
    precision = "bfloat16_autocast" if EMBEDDING_DEVICE.startswith("cuda") else "float32"
    if manifest["corpus_sha256"] != hashes["corpus_sha256"] or manifest["embedding_precision"] != precision:
        raise ValueError("Index snapshot or embedding precision differs from the frozen evaluation.")
    retriever = Retriever()
    verify_index(retriever.col, corpus)
    jieba.dt.tmp_dir = str(ROOT / ".cache")
    (ROOT / ".cache").mkdir(exist_ok=True)
    doc_ids = list(docs)
    configs = {name: CONFIGS[name] for name in config_names}
    bm25_keys = {(config.notation, config.terms) for config in configs.values()}
    depths = sorted({config.depth for config in configs.values()})
    print(f"Verified {len(doc_ids)} docs. Building BM25.", flush=True)
    bm25 = {False: BM25Okapi([list(jieba.cut(docs[key]["text"])) for key in doc_ids])}
    if any(notation for notation, _ in bm25_keys):
        bm25[True] = BM25Okapi([list(jieba.cut(normalized_notation(docs[key]["text"]))) for key in doc_ids])

    outputs = []
    with embedding_precision(EMBEDDING_DEVICE):
        for row in items:
            query = row["query"]
            embedding = retriever.model.encode([query], normalize_embeddings=True).tolist()
            dense = {depth: retriever.col.query(query_embeddings=embedding, n_results=depth)["ids"][0] for depth in depths}
            sparse = {}
            for notation, terms in bm25_keys:
                text = normalized_terms(query) if terms else query
                tokenized = list(jieba.cut(normalized_notation(text) if notation else text))
                scores = bm25[notation].get_scores(tokenized)
                sparse[notation, terms] = [doc_ids[i] for i in np.argsort(-scores, kind="stable")[:max(depths)]]
            candidates = {}
            for name, config in configs.items():
                dense_lane = dense[config.depth]
                sparse_lane = sparse[config.notation, config.terms][:config.depth]
                candidates[name] = {"dense": dense_lane, "bm25": sparse_lane,
                                    "fusion": candidate_ranking(dense_lane, sparse_lane, config.reserve)}
            outputs.append({"id": row["id"], "group": row["group"], "candidates": candidates})

    retriever.model.to("cpu")
    del retriever
    if EMBEDDING_DEVICE.startswith("cuda"):
        import torch
        torch.cuda.empty_cache()
    print(f"Reranking {len(outputs)} questions across {len(configs)} configurations.", flush=True)
    cross_encoder = CrossEncoder(str(RERANK_MODEL), device=EMBEDDING_DEVICE, local_files_only=True)
    with embedding_precision(EMBEDDING_DEVICE):
        cross_encoder.predict([("示例问题", "示例文档")], show_progress_bar=False)
        for row, result in zip(items, outputs, strict=True):
            for name, candidate in result["candidates"].items():
                front, tail = candidate["fusion"][:RERANK_COUNT], candidate["fusion"][RERANK_COUNT:]
                pairs = [(row["query"], reranker_text(docs[key]["text"], configs[name].solution_excerpt)) for key in front]
                scores = cross_encoder.predict(pairs, batch_size=8, show_progress_bar=False)
                candidate["rerank"] = sorted(front, key=dict(zip(front, scores, strict=True)).get, reverse=True) + tail
    return outputs


def score(outputs, gold):
    for row in outputs:
        accepted = set(gold[row["id"]])
        row["evidence_ids"] = gold[row["id"]]
        row["ranks"] = {name: {step: best_rank(ranking, accepted) for step, ranking in result.items()}
                        for name, result in row["candidates"].items()}

    summaries = {}
    for group in (*GROUPS, "all"):
        subset = [row for row in outputs if group in ("all", row["group"])]
        summaries[group] = {}
        for name in outputs[0]["candidates"]:
            ranks = [row["ranks"][name] for row in subset]
            final = [r["rerank"] or 21 for r in ranks]
            summaries[group][name] = {
                "total": len(subset),
                "lane_hits": sum(r["dense"] is not None or r["bm25"] is not None for r in ranks),
                "rerank_window_hits": sum(0 < (r["fusion"] or 0) <= RERANK_COUNT for r in ranks),
                "hit_at_1": sum(r == 1 for r in final),
                "hit_at_5": sum(r <= 5 for r in final),
                "hit_at_8": sum(r <= 8 for r in final),
                "mrr_at_5": round(mean(1 / r if r <= 5 else 0 for r in final), 6),
            }
    return summaries


def select_challenger(summary):
    """Ties keep the earliest, single-change-first, declaration order."""
    return max((name for name in CONFIGS if name != "baseline"), key=lambda name: (
        summary["all"][name]["hit_at_5"], summary["unseen"][name]["hit_at_5"], summary["all"][name]["hit_at_8"],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("audit", "develop", "fixed60"))
    args = parser.parse_args()
    fixed, corpus, docs, hashes = load_inputs()
    script_sha = digest(Path(__file__).read_bytes())
    development, dev_gold, dev_sha, audit = load_development(corpus, docs, hashes, fixed)
    if args.phase == "audit":
        print(json.dumps(audit, ensure_ascii=False))
        return

    provenance = {**hashes, "development_sha256": dev_sha, "script_sha256": script_sha}
    if args.phase == "develop":
        items, gold, names = development, dev_gold, list(CONFIGS)
    else:
        dev = json.loads(DEVELOPMENT_RESULTS.read_text(encoding="utf-8"))
        if any(dev.get(key) != value for key, value in provenance.items()):
            raise ValueError("Re-run development selection for the current experiment and inputs.")
        labels_raw = LABEL_FILE.read_bytes()
        labels = json.loads(labels_raw)
        if any(labels.get(key) != value for key, value in hashes.items()):
            raise ValueError("The fixed evidence labels do not match the queries and corpus.")
        provenance["label_sha256"] = digest(labels_raw)
        items, gold, names = fixed, {row["id"]: row["evidence_ids"] for row in labels["items"]}, ["baseline", dev["selected"]]

    started = perf_counter()
    rows = retrieve(items, names, corpus, docs, hashes)
    summary = score(rows, gold)
    result = {
        **provenance, "configs": {name: asdict(CONFIGS[name]) for name in names}, "summary": summary,
        "selected": select_challenger(summary) if args.phase == "develop" else names[-1],
        "elapsed_seconds": round(perf_counter() - started, 1), "items": rows,
    }
    if args.phase == "develop":
        result["overlap_audit"] = audit
        write_json(DEVELOPMENT_RESULTS, result)
    else:
        previous = json.loads(RANKING_FILE.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in hashes.items()):
            raise ValueError("The existing baseline uses a different query set or index.")
        rankings = {row["id"]: row["rankings"]["hybrid_rerank"] for row in previous["items"]}
        result["baseline_order_changed"] = [row["id"] for row in rows if row["candidates"]["baseline"]["rerank"] != rankings[row["id"]]]
        write_json(FINAL_RESULTS, result)
    print(json.dumps({"selected": result["selected"], **summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
