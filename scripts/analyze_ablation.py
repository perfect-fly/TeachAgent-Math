"""Summarize version comparisons by question ID, including incomplete runs."""

import argparse
import json
from pathlib import Path

from independent_eval_data import EVAL_DIR

RESULT_PATH = EVAL_DIR / "ablation_independent.json"


def index_rows(rows, mode):
    indexed = {}
    for row in rows:
        qid = row.get("question_id")
        if not qid:
            raise ValueError(f"{mode} output lacks question IDs. Rerun the evaluation.")
        if qid in indexed:
            raise ValueError(f"Duplicate {mode} question ID: {qid}")
        indexed[qid] = row
    return indexed


def summarize(details, expected_ids):
    base = index_rows(details["base"], "base")
    rag = index_rows(details["rag"], "rag")
    expected = set(expected_ids)
    if base.keys() != rag.keys() or not base.keys() <= expected:
        raise ValueError("Base and RAG question IDs must match and belong to the benchmark.")
    paired = [qid for qid in expected_ids if qid in base]
    for qid in paired:
        if base[qid]["gold"] != rag[qid]["gold"]:
            raise ValueError(f"Mismatched gold answer for {qid}")
    comparable = [qid for qid in paired if all(group[qid]["status"] != "error" for group in (base, rag))]
    rescue = [qid for qid in comparable if not base[qid]["ok"] and rag[qid]["ok"]]
    harm = [qid for qid in comparable if base[qid]["ok"] and not rag[qid]["ok"]]
    runs = {}
    for mode, indexed in (("base", base), ("rag", rag)):
        n = len(comparable)
        correct = sum(indexed[qid]["ok"] for qid in comparable)
        runs[mode] = {
            "correct": correct,
            "accuracy_on_comparable_pairs": correct / n if n else None,
            "unparsed_on_comparable_pairs": sum(indexed[qid]["status"] == "unparsed" for qid in comparable),
            "errors": sum(row["status"] == "error" for row in indexed.values()),
        }
    return {
        "expected": len(expected_ids),
        "recorded_pairs": len(paired),
        "comparable_pairs": len(comparable),
        "unrecorded_question_ids": [qid for qid in expected_ids if qid not in base],
        "excluded_error_question_ids": [qid for qid in paired if qid not in comparable],
        "runs": runs,
        "both_correct": sum(base[qid]["ok"] and rag[qid]["ok"] for qid in comparable),
        "both_incorrect": sum(not base[qid]["ok"] and not rag[qid]["ok"] for qid in comparable),
        "rescue_question_ids": rescue,
        "harm_question_ids": harm,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", nargs="?", type=Path, default=RESULT_PATH)
    args = parser.parse_args()
    data = json.loads(args.result.read_text(encoding="utf-8"))
    if "question_ids" not in data:
        parser.error("Historical output has no question IDs; it cannot support per-question comparisons.")
    print(json.dumps(summarize(data["details"], data["question_ids"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
