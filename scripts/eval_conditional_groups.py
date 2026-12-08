"""Replay the cash-payment error, four fresh cases, and the partial-answer regressions."""

import argparse
import sys
from pathlib import Path

from eval_cross_document import EVAL, PREVIOUS_SUITES
from eval_partial_explanation import RESULTS as PARTIAL_RESULTS, TEACHING_FILE, load_cases as load_partial_cases
from eval_stepwise_teaching import compare
from eval_teaching_knowledge import SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, write_json


OUT = EVAL / "conditional_groups"
CT = EVAL / "step_citations"
FRESH = OUT / "cases.json"


def load_cases():
    suite = read_json(CT / "cases.json")
    original = next(c for c in suite["cases"] if c["id"] == "CT-04")
    old = read_json(CT / "responses.json")
    baseline, = old["items"]["CT-04"]["arms"]["current"]
    query = "\n\n".join((original["problem"], suite["prompt_suffix"]))
    if old["settings"]["cases_sha256"] != digest((CT / "cases.json").read_bytes()) or query != baseline["query"]:
        raise ValueError("The frozen CT-04 request differs from the original citation evaluation.")

    partial, _, _, _ = load_partial_cases()
    last_run = read_json(PARTIAL_RESULTS)
    previous = {"CT-04": {**baseline, "retrieved_evidence_ids": [d["id"] for d in baseline["retrieved"]]}}
    for case in partial:
        case_id = case["id"]
        previous[case_id], = last_run["items"][case_id]["stepwise"]
        if case["problem"] != previous[case_id]["query"]:
            raise ValueError(f"Deployed partial explanation and original query differ for {case_id}.")

    fresh = read_json(FRESH)["cases"]
    if len(fresh) != 4 or len({c["id"] for c in fresh}) != 4:
        raise ValueError("Expected four distinct new cases.")
    primary = [{"id": "CT-04", "problem": query}, *fresh]
    requests = [
        {"id": c["id"], "problem": c["problem"], "mode": "explain",
         "turns": [{"level": 3, "query": ""}]}
        for c in primary
    ]
    return requests + partial, previous, fresh, old["settings"], last_run


def audit(fresh, base, examples, output):
    histories = (*PREVIOUS_SUITES, ("cross_document/cases.json", "cases"),
                 ("long_context_real/cases.json", "cases"), ("refusal_hallucination/cases.json", "cases"),
                 ("step_citations/cases.json", "cases"))
    question_pool = base + [
        {"id": c["id"], "source": source, "type": "question",
         "question": c.get("stem") or c.get("query") or c["problem"]}
        for source, key in histories for c in read_json(EVAL / source)[key]
    ] + [{"id": ex["id"], "source": "knowledge/example", "type": "question", "question": ex["stem"]}
         for ex in examples]
    overlaps = nearest_matches([{"id": c["id"], "stem": c["problem"]} for c in fresh], question_pool)
    if any(not match["accepted"] for match in overlaps):
        raise ValueError("A fresh case duplicates an existing question.")
    evidence = {}
    for case in fresh:
        for spec in case.get("evidence", []):
            row = base[int(spec["id"].removeprefix("doc-"))]
            if spec["anchor"] not in row["text"]:
                raise ValueError(f"Archived evidence differs for {spec['id']}.")
            evidence[spec["id"]] = {
                **{key: row[key] for key in ("source", "year", "exam", "qno")},
                "text_sha256": digest(row["text"].encode()),
            }
    write_json(output / "audit.json", {"cases_sha256": digest(FRESH.read_bytes()), "overlap": overlaps, "evidence": evidence})


def main(audit_only, output):
    requests, previous, fresh, citation_settings, partial = load_cases()
    raw, base = load_corpus()
    additions, refs, examples = load_knowledge(len(base))
    knowledge = read_json(EVAL / "teaching_knowledge" / "knowledge_manifest.json")
    if digest(raw) != knowledge["base_corpus_sha256"] or refs != knowledge["added"]:
        raise ValueError("Corpus differs from the audited snapshot.")
    audit(fresh, base, examples, output)
    if audit_only:
        return

    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, DEEPSEEK_API_KEY, DEEPSEEK_MODEL, EMBEDDING_PRECISION, TOP_K

    baseline = partial["settings"]
    index = {"corpus_sha256": knowledge["corpus_sha256"], "embedding_precision": EMBEDDING_PRECISION}
    if (not DEEPSEEK_API_KEY or CHROMA_DIR.name != SUPPLEMENTED_INDEX
            or read_json(CHROMA_DIR / "evaluation_manifest.json") != index):
        raise ValueError("Use the previous supplemented index and model credentials.")
    if (citation_settings["index_sha256"]["current"], baseline["corpus_sha256"]) != (index["corpus_sha256"],) * 2:
        raise ValueError("The original baselines used a different corpus.")
    if (DEEPSEEK_MODEL, EMBEDDING_PRECISION, TOP_K) != (
        citation_settings["model_requested"], citation_settings["embedding_precision"], citation_settings["v1_global_top_k"],
    ):
        raise ValueError("Model, encoding precision or original retrieval limit differs.")

    sources = {name: digest((ROOT / name).read_bytes()) for name in baseline["source_sha256"]}
    changed = {file for file, original in baseline["source_sha256"].items() if sources[file] != original}
    if changed - {TEACHING_FILE, "src/rag/generator.py"}:
        raise ValueError("Production code outside the teaching path differs.")
    if digest((ROOT / "app/index.html").read_bytes()) != baseline["page_sha256"]:
        raise ValueError("The original page differs.")
    settings = {
        **index, "retrieval": "hybrid", "model_requested": DEEPSEEK_MODEL, "temperature": baseline["temperature"],
        "sympy": False, "source_sha256": sources, "fresh_cases_sha256": digest(FRESH.read_bytes()),
        "prior_ct_responses_sha256": digest((CT / "responses.json").read_bytes()),
        "prior_partial_responses_sha256": digest(PARTIAL_RESULTS.read_bytes()),
    }
    result = compare(requests, base + additions, settings, variants=("stepwise",), result_path=output / "responses.json")
    if result["model_returned"] != partial["model_returned"]:
        raise ValueError("The actual model differs from the previous live run.")

    changes = {}
    for case_id, before in previous.items():
        after, = result["items"][case_id]["stepwise"]
        if (after["query"], after["retrieved_evidence_ids"]) != (before["query"], before["retrieved_evidence_ids"]):
            raise ValueError(f"The request or ordered retrieval changed for {case_id}.")
        changes[case_id] = {
            "before": {key: before.get(key) for key in ("answer", "steps", "next_question", "citations")},
            "after": {key: after[key] for key in ("answer", "steps", "next_question", "citations", "format_attempts")},
        }
    write_json(output / "comparison.json", {"settings": settings, "cases": changes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.audit_only, args.output_dir)
