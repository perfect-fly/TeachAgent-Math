"""Recheck the open Qwen cases affected by the second-stage closure fixes."""

import argparse
import sys

from eval_acceptance import compare
from eval_open_backend import EVAL, make_inspector
from eval_open_backend_final import OUT as ACCEPTANCE, configured_index, frozen_inputs, load_frozen_corpus
from eval_rewrite_grounding import OUT as REWRITE
from eval_teaching_knowledge import read_json
from independent_eval_data import ROOT, digest, write_json

OUT = EVAL / "second_stage_closure"
CONFIRMED = OUT / "confirmed"
CITATION_RECHECK = OUT / "citation_recheck"
DOMAIN_RECHECK = OUT / "domain_recheck"
NEW_CASES = (
    ("CLOSE-01", "把 x 加 5 后取以 3 为底的对数，再用 2 除以所得值，最后减 4。所得函数的完整定义域是什么？"),
    ("CLOSE-02", "给抛物线 y=x² 在 x=2 处作切线。求参数 k 使这条切线与 y=kx²+(4−2k)x−3 相切，并核对 k=0 能否成立。"),
)
ORIGINAL = ("O-RW-02", "O-RW-03", "O-RW-04", "O-RW-01",
            "O-XD-01", "O-XD-03", "O-XD-04", "O-XD-02", "O-RH-03",
            "O-LC-01", "O-LC-02")


def run(port, *, citations_only=False, domain_only=False):
    suite, old, manifest, packets, requests = frozen_inputs()
    base, additions, _, indexes = load_frozen_corpus(old)
    previous = REWRITE / "responses.json"
    prior = read_json(previous)
    pinned = prior["settings"]["source_sha256"]
    sources = {name: digest((ROOT / name).read_bytes()) for name in pinned}
    if {name for name in sources if sources[name] != pinned[name]} != {
        "src/rag/generator.py", "src/rag/teaching.py"
    }:
        raise ValueError("Expected changes only to teaching and generation.")
    archived = {case["id"]: case for case in requests}
    fresh_file = REWRITE / "cases.json"
    if digest(fresh_file.read_bytes()) != prior["settings"]["fresh_cases_sha256"]:
        raise ValueError("The two archived equation regression cases differ.")
    equation_cases = [{"id": item["id"], "category": "fresh_rewrite", "mode": "explain",
                       "problem": item["problem"], "turns": [{"query": "", "level": 3}]}
                      for item in read_json(fresh_file)["cases"]]
    new_cases = [{"id": key, "category": "fresh_closure", "mode": "explain", "problem": problem,
                  "turns": [{"query": suite["instructions"]["rewrite"], "level": 3}]}
                 for key, problem in NEW_CASES]
    selected = [*(archived[key] for key in ORIGINAL[:4]), *new_cases, *equation_cases,
                *(archived[key] for key in ORIGINAL[4:])]
    if citations_only:
        selected = selected[:6]
    if domain_only:
        selected = [case for case in selected if case["id"] in {"O-RW-04", "CLOSE-01"}]
    settings = {**old, "source_sha256": sources,
                "prior_rewrite_sha256": digest(previous.read_bytes()),
                "prior_acceptance_sha256": digest((ACCEPTANCE / "responses.json").read_bytes()),
                "fresh_cases_sha256": digest(fresh_file.read_bytes()),
                "selected_cases": [case["id"] for case in selected], "new_cases": dict(NEW_CASES)}
    index = configured_index(port, old, indexes)
    output = DOMAIN_RECHECK if domain_only else (CITATION_RECHECK if citations_only else CONFIRMED)
    compare(selected, base, additions, settings, index, output, arms=("current",),
            inspect_messages=make_inspector(selected, packets, manifest),
            allow_response_errors=True, record_completion_text=True)


def replay():
    from unittest.mock import Mock

    sys.path.insert(0, str(ROOT))
    from src.rag.generator import Generator
    from src.rag.teaching import packet_entries, parse_steps, render_steps, requested_packet_entries

    _, _, manifest, packets, _ = frozen_inputs()
    saved = ACCEPTANCE / "responses.json"
    sources = read_json(saved)["items"]
    experiments = [
        ("O-LC-01", 0, []),
        ("O-LC-02", 0, [r"\frac{x^2}{8} + \frac{y^2}{4} = 1", "8.5+8−3=13.5"]),
        ("O-XD-01", 0, [r"5 \times \dfrac{2}{3} = \dfrac{10}{3} \approx 3.33"]),
        ("O-XD-03", 0, [r"\begin{cases} x+y-5\leq 0, \\ 2x-y-1\geq 0, \\ x-2y+1\leq 0. \end{cases}",
                        r"\begin{pmatrix} 2 & 3 & c_1 \\ 0 & 1 & c_2 \end{pmatrix}"]),
        ("O-RH-03", 1, [r"\sin 18^\circ = \dfrac{\text{竖直高度}}{L} = \dfrac{3.2}{L}"]),
    ]
    fixtures, results = [], {}
    for key, turn, formulas in experiments:
        row = sources[key]["arms"]["current"][turn]
        steps, question = parse_steps(row["completions"][-1]["response_text"], "explain", 3)
        packet = packet_entries([packets[key]]) if key in packets else ()
        answer, checked, unresolved = render_steps(steps, question, {doc["id"] for doc in row["retrieved"]},
                                                   packet=packet)
        expected = [step["evidence_ids"] for step in row["steps"]]
        if [step["evidence_ids"] for step in checked] != expected or unresolved:
            raise ValueError(f"Unexpected citation changes in {key}.")
        fixture = {"id": key, "query": row["query"], "expectedMathContains": formulas,
                   "expectedCitations": [{"number": i, "ids": ids} for i, ids in enumerate(expected, 1)],
                   "response": {field: row[field] for field in ("mode", "teaching", "retrieval", "citations")}}
        fixture["response"].update(answer=answer, steps=checked, unresolved_evidence_ids=unresolved)
        if packet:
            spec = next(item for item in manifest["packets"] if item["id"] == key)
            fixture["expectedSteps"] = [{"number": i, "text": anchor["locator"]}
                                        for i, anchor in enumerate(spec["anchors"], 1)]
            fixture["expectedSidebarExcludes"] = ["未在本轮资料中找到"]
        if key == "O-LC-01":
            fixture["expectedFractions"] = ["64/3"]
        if key == "O-XD-01" and any(doc in checked[-1]["text"] for ids in expected for doc in ids):
            raise ValueError("The archived synthesis still repeats a previous evidence ID.")
        fixtures.append(fixture)
        results[key] = {"changed_steps": [step["number"] for old_step, step in zip(row["steps"], checked, strict=True)
                                          if step != old_step],
                        "citations": expected, "unresolved_before": row["unresolved_evidence_ids"],
                        "unresolved_after": unresolved}
    exploratory = OUT / "responses.json"
    if exploratory.is_file():
        exploratory_sha = digest(exploratory.read_bytes())
        earlier = read_json(exploratory)["items"]
        for key, attempts, first_source_step, expected_count in (("O-LC-01", 1, 1, 4), ("O-LC-02", 2, 2, 5)):
            if key not in earlier:
                continue
            row, = earlier[key]["arms"]["current"]
            if row.get("error") == "Expected steps and next_question.":
                packet = packet_entries([packets[key]])
                anchors = requested_packet_entries(row["query"], packet)
                generator = Generator.__new__(Generator)
                generator._chat = Mock(side_effect=[item["response_text"] for item in row["completions"]])
                steps, question, used = generator._generate_steps("", "", "explain", 3,
                                                                   packet=packet, requested=anchors)
                if len(anchors) != 3 or len(steps) != expected_count or used != attempts or question:
                    raise ValueError(f"The original response and retry did not recover as expected: {key}.")
                answer, checked, unresolved = render_steps(steps, question, {doc["id"] for doc in row["retrieved"]},
                                                           packet=packet)
                fixture = {
                    "id": f"{key}-bare-steps", "query": row["query"],
                    "expectedSteps": [{"number": i, "text": anchor.locator}
                                      for i, anchor in enumerate(anchors, first_source_step)],
                    "expectedSidebarExcludes": ["未在本轮资料中找到"],
                    "response": {"mode": "explain", "teaching": "stepwise", "retrieval": "hybrid",
                                 "answer": answer, "steps": checked, "citations": [],
                                 "unresolved_evidence_ids": unresolved},
                }
                if key == "O-LC-01":
                    fixture["expectedFractions"] = ["64/3"]
                else:
                    fixture["expectedMathContains"] = ["13.5"]
                fixtures.append(fixture)
                results[fixture["id"]] = {"previous_error": row["error"], "parsed_as_complete": True,
                                          "format_attempts": used,
                                          "prompt_tokens": [item["prompt_tokens"] for item in row["completions"][:used]],
                                          "exploratory_responses_sha256": exploratory_sha}
    live_responses = CONFIRMED / "responses.json"
    if live_responses.is_file():
        live = read_json(live_responses)["items"]
        for key, first_step, final in (("O-LC-01", 2, "64/3"), ("O-LC-02", 1, "27/2")):
            if key not in live:
                continue
            row, = live[key]["arms"]["current"]
            if row["status"] != "ok":
                continue
            spec = next(item for item in manifest["packets"] if item["id"] == key)
            fixture = {
                "id": f"{key}-actual", "query": row["query"], "expectedFractions": [final],
                "expectedSteps": [{"number": i, "text": anchor["locator"]}
                                  for i, anchor in enumerate(spec["anchors"], first_step)],
                "expectedSidebarExcludes": ["未在本轮资料中找到"],
                "response": {field: row[field] for field in (
                    "mode", "teaching", "retrieval", "citations", "answer", "steps", "unresolved_evidence_ids"
                )},
            }
            if key == "O-LC-02":
                fixture["expectedMathContains"] = [r"\frac{x^2}{8} + \frac{y^2}{4} = 1"]
            fixtures.append(fixture)
        if "O-XD-02" in live:
            row, = live["O-XD-02"]["arms"]["current"]
            if row["status"] == "ok" and r"\triangle ABC" in row["answer"]:
                steps, question = parse_steps(row["completions"][-1]["response_text"], "explain", 3)
                answer, checked, unresolved = render_steps(steps, question, {doc["id"] for doc in row["retrieved"]})
                fixtures.append({
                    "id": "O-XD-02-actual", "query": row["query"],
                    "expectedMathContains": [r"\triangle ABC"], "expectedFractions": ["7/24"],
                    "expectedCitations": [{"number": 1, "ids": ["doc-010418"]},
                                          {"number": 2, "ids": ["doc-010825"]}, {"number": 3, "ids": []}],
                    "response": {"mode": row["mode"], "teaching": row["teaching"], "retrieval": row["retrieval"],
                                 "answer": answer, "steps": checked, "citations": row["citations"],
                                 "unresolved_evidence_ids": unresolved},
                })
    citation_responses = CITATION_RECHECK / "responses.json"
    if citation_responses.is_file():
        item = read_json(citation_responses)["items"].get("O-RW-03")
        if item:
            row, = item["arms"]["current"]
            if row["status"] == "ok":
                raw = row["completions"][row["format_attempts"] - 1]["response_text"]
                steps, question = parse_steps(raw, "explain", 3)
                for step, shown in zip(steps, row["steps"], strict=True):
                    step["evidence_ids"] = shown["evidence_ids"]
                answer, checked, unresolved = render_steps(steps, question, {doc["id"] for doc in row["retrieved"]})
                fixtures.append({
                    "id": "O-RW-03-actual", "query": row["query"],
                    "expectedMathContains": ["g(x) = 8x^{2} + (8+2)x + 1 = 8x^{2} + 10x + 1", "g'(x) = 16x + 10"],
                    "expectedCitations": [{"number": 3, "ids": ["doc-010427"]}],
                    "response": {"mode": row["mode"], "teaching": row["teaching"], "retrieval": row["retrieval"],
                                 "answer": answer, "steps": checked, "citations": row["citations"],
                                 "unresolved_evidence_ids": unresolved},
                })
    write_json(OUT / "browser_fixtures.json", fixtures)
    names = ("src/rag/generator.py", "src/rag/teaching.py", "app/index.html")
    sources = {name: digest((ROOT / name).read_bytes()) for name in names}
    write_json(OUT / "archived_replay.json", {"archived_responses_sha256": digest(saved.read_bytes()),
                                             "source_sha256": sources, "items": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8124)
    parser.add_argument("--replay", action="store_true")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--citations-only", action="store_true")
    scope.add_argument("--domain-only", action="store_true")
    args = parser.parse_args()
    if args.replay:
        replay()
    else:
        run(args.port, citations_only=args.citations_only, domain_only=args.domain_only)
