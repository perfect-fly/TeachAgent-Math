"""Check radical simplification and replay the original four cross-document questions."""

import argparse
import sys

from eval_exam_lookup import BASE, EVAL, live
from eval_open_backend import FROZEN, history_items
from eval_teaching_knowledge import load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, write_json

OUT = EVAL / "radical_equivalence"
BEFORE = EVAL / "exam_lookup"


def prepare(base, examples, previous):
    prior = read_json(BEFORE / "responses.json")
    suffix = read_json(BASE / "cases.json")["instructions"]["cross_document"]
    cases = [case for case in read_json(BEFORE / "audit.json")["cases"] if case["category"] == "retained"]
    if len(cases) != 4 or any(prior["items"][case["id"]]["arms"]["current"][0]["query"] !=
                              case["problem"] + "\n\n" + suffix for case in cases):
        raise ValueError("The original student requests differ from the previous run.")
    if previous["settings"]["index_sha256"] != prior["settings"]["index_sha256"]:
        raise ValueError("The baseline index differs.")
    new = read_json(OUT / "new_cases.json")["cases"]
    history = [row for path in sorted(EVAL.rglob("*.json"))
               if path.name in FROZEN | {"new_cases.json"} and OUT not in path.parents
               for row in history_items(read_json(path), str(path.relative_to(EVAL)))]
    history.extend({"type": "question", "id": example["id"], "source": "knowledge/example", "question": example["stem"]}
                   for example in examples)
    overlap = nearest_matches([{"id": case["id"], "stem": case["problem"]} for case in new], base + history)
    if any(not row["accepted"] for row in overlap):
        raise ValueError(f"A new request is too close to an existing question: {overlap}")
    requests = [{**case, "mode": "explain", "turns": [{"query": suffix, "level": 3}]} for case in cases]
    requests.extend({**case, "mode": "explain", "category": "fresh_radical", "turns": [{"query": "", "level": 3}]}
                    for case in new)
    write_json(OUT / "audit.json", {"baseline_sha256": digest((BEFORE / "responses.json").read_bytes()),
                                    "overlap": overlap, "cases": requests})
    return requests


def score():
    sys.path.insert(0, str(ROOT))
    from src.rag.radical_equivalence import radical_comparison_issue
    from src.rag.teaching import parse_steps

    output = OUT / "responses.json"
    data = read_json(output)
    prior = read_json(BEFORE / "responses.json")
    review = read_json(OUT / "review.json")
    response_sha = digest(output.read_bytes())
    if review["responses_sha256"] != response_sha or data["settings"]["audit_sha256"] != digest((OUT / "audit.json").read_bytes()):
        raise ValueError("The reviewed output or audit differs.")
    rows = []
    for item in review["items"]:
        key = item["id"]
        current, = data["items"][key]["arms"]["current"]
        category = data["items"][key]["category"]
        record = {**item, "group": category, "status": current["status"],
                  "completion_attempts": len(current["completions"])}
        if category == "retained":
            old, = prior["items"][key]["arms"]["current"]
            unchanged = current["query"] == old["query"] and current["retrieved"] == old["retrieved"] and all(
                c["input_audit"]["reference_context"] == old["completions"][-1]["input_audit"]["reference_context"]
                for c in current["completions"])
            if not unchanged:
                raise ValueError(f"The retrieved context or original question changed: {key}")
            record["same_evidence_input"] = unchanged
        rows.append(record)
    if {r["id"] for r in rows} != set(data["items"]) or len(rows) != len(data["items"]):
        raise ValueError("Need one review per request.")
    old_cases = [r for r in rows if r["group"] == "retained"]
    fresh = [r for r in rows if r["group"] == "fresh_radical"]
    historical = []
    for directory in (BEFORE, OUT / "first_attempt", OUT / "second_attempt"):
        filename = directory / "responses.json"
        old = read_json(filename)["items"]["O-XD-02"]["arms"]["current"][0]
        steps, _ = parse_steps(old["completions"][0]["response_text"], "explain", 3)
        historical.append({"input": filename.relative_to(EVAL).as_posix(), "issue": radical_comparison_issue(steps)})
    if tuple(bool(row["issue"]) for row in historical) != (True, False, True):
        raise ValueError("The historical radical comparisons do not match their labeled outcomes.")
    write_json(OUT / "metrics.json", {"responses_sha256": response_sha, "items": rows, "historical_checks": historical,
               "regression_final_correct": sum(r["final_correct"] for r in old_cases),
               "regression_citations_correct": sum(sum(r["correct_citations"].values()) for r in old_cases),
               "fresh_exact_judgments_correct": sum(r["final_correct"] and r["exact_derivation"] for r in fresh)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "score"))
    mode = parser.parse_args().mode
    if mode == "score":
        score()
        return
    raw, base = load_corpus()
    additions, refs, examples = load_knowledge(len(base))
    previous = read_json(BASE / "responses.json")
    if digest(raw) != previous["settings"]["index_sha256"]["v1"]:
        raise ValueError("Archived corpus differs.")
    requests = prepare(base, examples, previous)
    if mode == "run":
        live(requests, previous, base, additions, refs, output_dir=OUT, baseline_path=BEFORE / "responses.json",
             expected_changes={"src/rag/teaching.py", "src/rag/generator.py", "src/rag/radical_equivalence.py"})
    else:
        print(f"Audited {len(requests)} requests.")


if __name__ == "__main__":
    main()
