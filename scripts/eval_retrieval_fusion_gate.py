"""Evaluate a relevance margin for replacing shallow retrieval candidates."""

import argparse
import json
from math import isfinite
from pathlib import Path

from eval_ablation import embedding_precision
from eval_independent_retrieval import (
    LABEL_FILE, RERANK_COUNT, RERANK_DOC_CHARS, RERANK_MODEL, RERANK_REVISION, load_inputs,
)
from eval_retrieval_followup import load_development, score
from eval_retrieval_fusion_fill import DEV_OUTPUT as FILL_DEV, FIXED_OUTPUT as FILL_FIXED
from eval_retrieval_fusion_fill import read_rankings, was_hit
from independent_eval_data import ROOT, digest, write_json

OUT = ROOT / "data" / "eval" / "retrieval_fusion_gate"
DEV_OUTPUT = OUT / "development_results.json"
FIXED_OUTPUT = OUT / "fixed60_results.json"
MARGINS = {"margin_2": 2.0, "margin_1": 1.0, "margin_0_5": 0.5}
VISIBLE_COUNT = 8


def apply_gate(baseline, proposals, scores, margin):
    """Replace the weakest rerank candidate when a proposal clears the visible cutoff."""
    ranked = list(baseline)
    decisions = []
    for doc in sorted(proposals, key=scores.get, reverse=True):
        cutoff_doc = ranked[VISIBLE_COUNT - 1]
        difference = scores[doc] - scores[cutoff_doc]
        accepted = difference > margin
        displaced = ranked[-1] if accepted else None
        if accepted:
            ranked[-1] = doc
            ranked.sort(key=scores.get, reverse=True)
        decisions.append({
            "id": doc, "score": scores[doc], "cutoff_id": cutoff_doc, "cutoff_score": scores[cutoff_doc],
            "difference": difference, "accepted": accepted, "displaced_id": displaced,
        })
    return ranked, decisions


def choose(summary):
    return max(MARGINS, key=lambda name: (
        summary["unseen"][name]["hit_at_8"], summary["all"][name]["hit_at_8"],
        summary["unseen"][name]["hit_at_5"], summary["all"][name]["hit_at_5"],
    ))


def evaluate(items, rows, forced_rankings, docs, names, device):
    import torch
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(str(RERANK_MODEL), device=device, local_files_only=True, activation_fn=torch.nn.Identity())
    with embedding_precision(device):
        model.predict([("示例问题", "示例文档")], show_progress_bar=False)
        for item, row in zip(items, rows, strict=True):
            baseline = row["candidates"]["baseline"]
            deep = row["candidates"]["deeper"]
            original_window = baseline["fusion"][:RERANK_COUNT]
            forced_window = forced_rankings[row["id"]]["fusion"][:RERANK_COUNT]
            proposals = [doc for doc in forced_window if doc not in original_window]
            expected = [doc for doc in deep["fusion"] if doc not in original_window][:2]
            if proposals != expected:
                raise ValueError(f"Unexpected deep proposals for {row['id']}.")

            scores = {}
            for batch in (original_window, proposals):
                if batch:
                    pairs = [(item["query"], docs[doc]["text"][:RERANK_DOC_CHARS]) for doc in batch]
                    values = model.predict(pairs, batch_size=8, show_progress_bar=False)
                    scores.update(zip(batch, map(float, values), strict=True))
            if not all(map(isfinite, scores.values())):
                raise ValueError(f"Non-finite reranker score for {row['id']}.")
            original_order = baseline["rerank"][:RERANK_COUNT]
            if sorted(original_window, key=scores.get, reverse=True) != original_order:
                raise ValueError(f"The replayed reranker differs from baseline for {row['id']}.")

            row["candidates"]["forced_fill"] = forced_rankings[row["id"]]
            row["scores"] = scores
            row["gate"] = {}
            for name in names:
                ranking, decisions = apply_gate(original_order, proposals, scores, MARGINS[name])
                admitted = [doc for doc in proposals if doc in ranking]
                fusion_front = [doc for doc in original_window if doc in ranking] + admitted
                tail = [doc for doc in baseline["fusion"] if doc not in ranking][:len(baseline["fusion"]) - RERANK_COUNT]
                row["candidates"][name] = {
                    "dense": deep["dense"], "bm25": deep["bm25"], "fusion": fusion_front + tail, "rerank": ranking + tail,
                }
                row["gate"][name] = decisions


def review(rows, selected):
    def describe(row):
        return {
            "id": row["id"], "group": row["group"],
            "ranks": {name: row["ranks"][name]["rerank"] for name in ("baseline", "forced_fill", selected)},
            "recovered": was_hit(row, selected, VISIBLE_COUNT),
        }

    return {
        "prior_fill_top8_losses": [describe(row) for row in rows if was_hit(row, "baseline", VISIBLE_COUNT)
                                  and not was_hit(row, "forced_fill", VISIBLE_COUNT)],
        "from_baseline_top8": {
            "enters": [describe(row) for row in rows if not was_hit(row, "baseline", VISIBLE_COUNT)
                       and was_hit(row, selected, VISIBLE_COUNT)],
            "leaves": [describe(row) for row in rows if was_hit(row, "baseline", VISIBLE_COUNT)
                       and not was_hit(row, selected, VISIBLE_COUNT)],
        },
        "accepted_queries": sum(any(d["accepted"] for d in row["gate"][selected]) for row in rows),
        "accepted_candidates": sum(d["accepted"] for row in rows for d in row["gate"][selected]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "fixed60"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    fixed, corpus, docs, hashes = load_inputs()
    development, dev_gold, dev_sha, _ = load_development(corpus, docs, hashes, fixed)
    dev_raw = FILL_DEV.read_bytes()
    provenance = {
        **hashes, "development_sha256": dev_sha, "development_candidates_sha256": digest(dev_raw),
        "script_sha256": digest(Path(__file__).read_bytes()), "reranker_revision": RERANK_REVISION,
        "device": args.device,
    }
    if args.phase == "develop":
        items, gold, names, raw = development, dev_gold, list(MARGINS), dev_raw
    else:
        dev = json.loads(DEV_OUTPUT.read_text(encoding="utf-8"))
        if any(dev.get(key) != value for key, value in provenance.items()) or dev["selected"] != choose(dev["summary"]):
            raise ValueError("Development decision is stale. Re-run develop first.")
        label_raw = LABEL_FILE.read_bytes()
        labels = json.loads(label_raw)
        if any(labels.get(key) != value for key, value in hashes.items()):
            raise ValueError("Evidence labels do not match the fixed queries and corpus.")
        hashes["label_sha256"] = digest(label_raw)
        items, gold, names, raw = fixed, {r["id"]: r["evidence_ids"] for r in labels["items"]}, [dev["selected"]], FILL_FIXED.read_bytes()

    outputs = read_rankings(raw, items, docs, gold, {**hashes, "development_sha256": dev_sha})
    forced_rankings = {r["id"]: r["candidates"]["keep8"] for r in json.loads(raw)["items"]}
    print(f"Scoring at most two deep candidates for each of {len(items)} queries.", flush=True)
    evaluate(items, outputs, forced_rankings, docs, names, args.device)
    summary = score(outputs, gold)
    selected = choose(summary) if args.phase == "develop" else names[0]
    result = {
        **provenance, **hashes, "source_sha256": digest(raw), "margins": {name: MARGINS[name] for name in names},
        "selected": selected, "summary": summary, "review": review(outputs, selected), "items": outputs,
    }
    write_json(DEV_OUTPUT if args.phase == "develop" else FIXED_OUTPUT, result)
    print(json.dumps({"selected": selected, "summary": summary, "review": result["review"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
