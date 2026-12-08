"""Check exact substitutions on frozen dialogues and new finite sums."""

import argparse
from fractions import Fraction
from pathlib import Path

from eval_acceptance import load_cases
from eval_answer_rendering import run
from eval_teaching_knowledge import load_knowledge, read_json
from eval_telescoping import CASES as TELESCOPING_CASES
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, write_json

OUT = ROOT / "data" / "eval" / "telescoping_substitution"
CASES = OUT / "cases.json"
HARD_03 = {"linear": [4, -2], "bounds": [1, 5], "shift": 2, "factor": [1, 8]}


def check_substitution(steps, reference):
    slope, intercept = reference["linear"]
    start, stop = reference["bounds"]
    shift = reference["shift"]
    factor = Fraction(*reference["factor"])

    # Compute the answer by adding the unsimplified differences over the original range.
    total = factor * sum(
        Fraction(1, slope * n + intercept) - Fraction(1, slope * (n + shift) + intercept)
        for n in range(start, stop + 1)
    )
    positive = [n for n in range(start, stop + 1) if not start <= n - shift <= stop]
    negative = [n for n in range(start + shift, stop + shift + 1) if not start <= n <= stop]
    expected = {n: slope * n + intercept for n in positive + negative}
    exact_steps = len(steps) >= 2 and steps[-2]["text"].startswith("按通项") and steps[-1]["text"].startswith("代入保留项")
    checked = exact_steps and all(
        rf"a_{{{n}}}={slope}\cdot({n}){intercept:+d}={value}" in steps[-2]["text"]
        for n, value in expected.items()
    )
    answer_tex = (rf"\frac{{{abs(total.numerator)}}}{{{total.denominator}}}" if total.denominator != 1
                  else str(abs(total.numerator)))
    answer_tex = ("-" if total < 0 else "") + answer_tex
    final_correct = exact_steps and steps[-1]["text"].endswith(rf"={answer_tex}.\]")
    return {
        "positive_indices": positive, "negative_indices": negative, "expected_values": expected,
        "expected_fraction": str(total), "exact_steps": exact_steps,
        "all_substitutions_correct": checked, "final_correct": final_correct,
    }


def audit_cases(fresh):
    _, corpus = load_corpus()
    _, _, examples = load_knowledge(len(corpus))
    previous = load_cases() + read_json(TELESCOPING_CASES)["new_cases"]
    sources = [
        {"id": case["id"], "question": case["problem"], "type": "question", "source": "previous eval"}
        for case in previous
    ] + [{"id": case["id"], "question": case["stem"], "type": "question", "source": "knowledge"}
         for case in examples]
    rows = nearest_matches([{"id": item["id"], "stem": item["problem"]} for item in fresh], corpus + sources)
    write_json(OUT / "overlap_audit.json", {"cases_sha256": digest(CASES.read_bytes()), "items": rows})
    if not all(row["accepted"] for row in rows):
        raise ValueError("A fresh case is too similar to an indexed or previous evaluation problem.")


def main(output):
    fresh = read_json(CASES)["fresh"]
    audit_cases(fresh)
    extras = {item["id"]: {
        "endpoint": "/api/chat",
        "body": {"query": item["problem"], "history": [], "level": 3, "retrieval": "hybrid", "teaching": "stepwise"},
    } for item in fresh}
    state = run(output, ["HARD-03", *extras, "REG-02"], 1, extra_cases=extras)
    reference = {"HARD-03": HARD_03, **{item["id"]: item["reference"] for item in fresh}}
    for case, spec in reference.items():
        sample = state["cases"][case]["samples"][0]
        sample["arithmetic_check"] = check_substitution(sample["api"].get("steps", []), spec)
    write_json(output, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "responses.json")
    main(parser.parse_args().output)
