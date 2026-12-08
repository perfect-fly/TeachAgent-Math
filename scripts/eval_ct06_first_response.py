"""Record each real completion and validation decision for the original CT-06 request."""

import argparse
from pathlib import Path

from eval_answer_rendering import run
from eval_stratified_sampling_followup import replay_requests
from independent_eval_data import ROOT


OUT = ROOT / "data" / "eval" / "ct06_first_response"
CASE_ID = "CT-06"


def main(output, sample_count):
    cases, _, previous, _ = replay_requests()
    case = next(c for c in cases if c["id"] == CASE_ID)
    setup = {
        "endpoint": "/api/chat",
        "body": {"query": case["problem"], "history": [], "level": case["turns"][0]["level"],
                 "retrieval": "hybrid", "teaching": "stepwise"},
        "original_evidence_ids": previous[CASE_ID]["retrieved_evidence_ids"],
    }
    results = run(output, [CASE_ID], sample_count, extra_cases={CASE_ID: setup})
    for sample in results["cases"][CASE_ID]["samples"]:
        if sample["status"] == "ok" and sample["api"]["retrieved_evidence_ids"] != setup["original_evidence_ids"]:
            raise ValueError("The ordered evidence differs from the frozen CT-06 request.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "first_response.json")
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    main(args.output, args.samples)
