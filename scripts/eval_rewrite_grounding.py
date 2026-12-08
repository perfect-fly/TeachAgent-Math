"""Verify that near-neighbor examples do not override a student's complete equation."""

import argparse

from eval_acceptance import compare
from eval_open_backend import EVAL, FROZEN, history_items
from eval_open_backend_final import OUT as PRIOR, configured_index, frozen_inputs, load_frozen_corpus
from eval_refusal_hallucination import inspect_messages
from eval_teaching_knowledge import read_json
from independent_eval_data import ROOT, digest, nearest_matches, write_json

OUT = EVAL / "open_rewrite_grounding"
CASES = OUT / "cases.json"


def fresh_cases(base, additions, examples):
    cases = read_json(CASES)["cases"]
    histories = [row for path in sorted(EVAL.rglob("*.json"))
                 if OUT not in path.parents and path.name in FROZEN | {"new_cases.json", "suite.json"}
                 for row in history_items(read_json(path), path.relative_to(EVAL).as_posix())]
    histories.extend({"type": "question", "id": ex["id"], "source": "knowledge/example", "question": ex["stem"]}
                     for ex in examples)
    overlap = nearest_matches([{"id": case["id"], "stem": case["problem"]} for case in cases],
                              base + additions + histories)
    if len(cases) != 2 or len({case["id"] for case in cases}) != 2 or not all(row["accepted"] for row in overlap):
        raise ValueError("Expected two independent questions with distinct IDs.")
    write_json(OUT / "overlap.json", {"cases_sha256": digest(CASES.read_bytes()), "items": overlap})
    return [{"id": case["id"], "category": "fresh_rewrite", "mode": "explain", "problem": case["problem"],
             "turns": [{"query": "", "level": 3}]} for case in cases]


def run(port):
    _, old, _, _, requests = frozen_inputs()
    baseline_file = PRIOR / "responses.json"
    baseline = read_json(baseline_file)
    base, additions, examples, indexes = load_frozen_corpus(old)
    previous_sources = baseline["settings"]["source_sha256"]
    sources = {name: digest((ROOT / name).read_bytes()) for name in previous_sources}
    changes = {key for key in sources if sources[key] != previous_sources[key]}
    if changes != {"src/rag/teaching.py", "src/rag/generator.py"}:
        raise ValueError(f"Expected changes only to teaching and generation, found {changes}.")
    retained = [case for case in requests if case["category"] == "rewrite"]
    if len(retained) != 4:
        raise ValueError("Expected all four original rewrite cases.")
    index = configured_index(port, old, indexes)
    fresh = fresh_cases(base, additions, examples)
    runs = [retained[0], *fresh, *retained[1:]]
    settings = {**baseline["settings"], "source_sha256": sources,
                "prior_acceptance_sha256": digest(baseline_file.read_bytes()),
                "fresh_cases_sha256": digest(CASES.read_bytes())}
    compare(runs, base, additions, settings, index, OUT, inspect_messages=inspect_messages,
            allow_response_errors=True, arms=("current",), record_completion_text=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8124)
    run(parser.parse_args().port)
