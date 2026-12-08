"""Test protected shallow fusion followed by deep-candidate backfill."""

import argparse
import json
from itertools import chain
from pathlib import Path

from eval_ablation import embedding_precision
from eval_independent_retrieval import (
    LABEL_FILE, RERANK_COUNT, RERANK_DOC_CHARS, RERANK_MODEL, RERANK_REVISION, load_inputs,
)
from eval_retrieval_followup import DEVELOPMENT_RESULTS, FINAL_RESULTS, load_development, score
from independent_eval_data import ROOT, digest, write_json

OUT = ROOT / "data" / "eval" / "retrieval_fusion_fill"
DEV_OUTPUT = OUT / "development_results.json"
FIXED_OUTPUT = OUT / "fixed60_results.json"
KEEP_COUNTS = {"keep8": 8, "keep6": 6}
PREVIOUS_METHODS = ("baseline", "deeper")


def fill_candidates(shallow, deep, keep):
    """Reserve the shallow prefix and spend unused rerank slots on new candidates."""
    shallow_window = set(shallow[:RERANK_COUNT])
    additions = [doc for doc in deep if doc not in shallow_window][:RERANK_COUNT - keep]
    return list(dict.fromkeys(chain(shallow[:keep], additions, shallow[keep:], deep)))[:len(shallow)]


def select(summary):
    return max(KEEP_COUNTS, key=lambda name: (
        summary["unseen"][name]["hit_at_8"], summary["all"][name]["hit_at_8"],
        summary["unseen"][name]["hit_at_5"], summary["all"][name]["hit_at_5"],
    ))


def read_rankings(raw, items, docs, gold, hashes):
    stored = json.loads(raw)
    if any(stored.get(key) != value for key, value in hashes.items()):
        raise ValueError("Stored candidate rankings do not match this evaluation's inputs.")
    retrieval = {row["id"]: row for row in stored["items"]}
    if len(stored["items"]) != len(items) or set(retrieval) != {row["id"] for row in items}:
        raise ValueError("Stored rankings must have one record per query.")

    outputs = []
    for item in items:
        row = retrieval[item["id"]]
        if item["group"] != row["group"] or set(row["evidence_ids"]) != set(gold[item["id"]]):
            raise ValueError(f"Stored group or evidence IDs differ for {item['id']}.")
        candidates = {name: row["candidates"][name] for name in PREVIOUS_METHODS}
        for name, lists in candidates.items():
            if set(lists) != {"dense", "bm25", "fusion", "rerank"} or any(
                len(ranking) != len(set(ranking)) or any(doc not in docs for doc in ranking)
                for ranking in lists.values()
            ):
                raise ValueError(f"Invalid candidate IDs for {item['id']} / {name}.")
            if len(lists["fusion"]) != len(lists["rerank"]) or set(lists["fusion"]) != set(lists["rerank"]):
                raise ValueError(f"Rerank candidate pool differs for {item['id']} / {name}.")
        outputs.append({"id": item["id"], "group": item["group"], "candidates": candidates})
    return outputs


def rerank_fill(items, outputs, docs, names, device):
    from sentence_transformers import CrossEncoder

    cross_encoder = CrossEncoder(str(RERANK_MODEL), device=device, local_files_only=True)
    with embedding_precision(device):
        cross_encoder.predict([("示例问题", "示例文档")], show_progress_bar=False)
        for item, row in zip(items, outputs, strict=True):
            shallow = row["candidates"]["baseline"]
            deep = row["candidates"]["deeper"]
            for name in names:
                fusion = fill_candidates(shallow["fusion"], deep["fusion"], KEEP_COUNTS[name])
                front = fusion[:RERANK_COUNT]
                pairs = [(item["query"], docs[key]["text"][:RERANK_DOC_CHARS]) for key in front]
                scores = cross_encoder.predict(pairs, batch_size=8, show_progress_bar=False)
                order = sorted(front, key=dict(zip(front, scores, strict=True)).get, reverse=True)
                row["candidates"][name] = {
                    "dense": deep["dense"], "bm25": deep["bm25"], "fusion": fusion,
                    "rerank": order + fusion[RERANK_COUNT:],
                }


def was_hit(row, method, k):
    rank = row["ranks"][method]["rerank"]
    return rank is not None and rank <= k


def transitions(outputs, selected):
    previous_losses = [row for row in outputs if was_hit(row, "baseline", 8) and not was_hit(row, "deeper", 8)]
    return {
        "previous_top8_losses": [
            {"id": row["id"], "group": row["group"],
             "ranks": {name: values["rerank"] for name, values in row["ranks"].items()},
             "recovered": was_hit(row, selected, 8)} for row in previous_losses
        ],
        "against_baseline": {
            field: {
                "enters": [row["id"] for row in outputs if not was_hit(row, "baseline", k) and was_hit(row, selected, k)],
                "leaves": [row["id"] for row in outputs if was_hit(row, "baseline", k) and not was_hit(row, selected, k)],
            }
            for field, k in (("top5", 5), ("top8", 8))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "fixed60"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    fixed, corpus, docs, hashes = load_inputs()
    development, dev_gold, dev_sha, _ = load_development(corpus, docs, hashes, fixed)
    dev_source = DEVELOPMENT_RESULTS.read_bytes()
    provenance = {
        **hashes, "development_sha256": dev_sha, "development_candidates_sha256": digest(dev_source),
        "script_sha256": digest(Path(__file__).read_bytes()), "device": args.device, "reranker_revision": RERANK_REVISION,
    }
    if args.phase == "develop":
        items, gold, names, source = development, dev_gold, list(KEEP_COUNTS), dev_source
    else:
        dev = json.loads(DEV_OUTPUT.read_text(encoding="utf-8"))
        if any(dev.get(key) != value for key, value in provenance.items()) or dev["selected"] != select(dev["summary"]):
            raise ValueError("The development decision is stale. Re-run develop first.")
        labels_raw = LABEL_FILE.read_bytes()
        labels = json.loads(labels_raw)
        if any(labels.get(key) != value for key, value in hashes.items()):
            raise ValueError("The fixed evidence labels do not match the frozen query and corpus.")
        hashes["label_sha256"] = digest(labels_raw)
        items, gold, names, source = fixed, {r["id"]: r["evidence_ids"] for r in labels["items"]}, [dev["selected"]], FINAL_RESULTS.read_bytes()

    outputs = read_rankings(source, items, docs, gold, {**hashes, "development_sha256": dev_sha})
    print(f"Replaying {len(items)} queries with {len(names)} backfill configurations.", flush=True)
    rerank_fill(items, outputs, docs, names, args.device)
    summary = score(outputs, gold)
    selected = select(summary) if args.phase == "develop" else names[0]
    result = {
        **provenance, **hashes, "candidate_source_sha256": digest(source),
        "keep_counts": {name: KEEP_COUNTS[name] for name in names}, "summary": summary, "selected": selected,
        "transitions": transitions(outputs, selected), "items": outputs,
    }
    write_json(DEV_OUTPUT if args.phase == "develop" else FIXED_OUTPUT, result)
    print(json.dumps({"selected": selected, "summary": summary, "transitions": result["transitions"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
