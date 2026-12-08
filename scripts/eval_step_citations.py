"""Measure citation precision, recall, and F1 on frozen evidence-dependent steps."""

import argparse
import re
import sys
from collections import Counter

from eval_acceptance import ARMS, compare
from eval_cross_document import ACCEPTANCE, EVAL, PREVIOUS_SUITES
from eval_refusal_hallucination import inspect_messages
from eval_teaching_knowledge import ORIGINAL_INDEX, SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, normalize, write_json


OUT = EVAL / "step_citations"
CASES = OUT / "cases.json"
RESPONSES = OUT / "responses.json"
REVIEW = OUT / "review.json"
REFERENCE_HEADER = re.compile(r"(?m)^\[\d+\] (?:证据 ID：(doc-\d{6}) \| )?类型：")
SUPPORT_LABELS = {"direct", "wrong_application", "wrong_step", "topic_only", "unmapped", "unavailable"}


def audit(suite, base, examples):
    cases = suite["cases"]
    if len(cases) != 6 or len({c["id"] for c in cases}) != 6:
        raise ValueError("Expected six distinct questions.")
    stems = Counter(normalize(d["question"])[0] for d in base if d["type"] == "question")
    evidence = {}
    for case in cases:
        if [step["id"] for step in case["steps"]] != ["A", "B"]:
            raise ValueError(f"Expected two evidence-dependent steps for {case['id']}.")
        for step in case["steps"]:
            doc_id = step["evidence_id"]
            if not re.fullmatch(r"doc-\d{6}", doc_id):
                raise ValueError(f"Bad evidence ID: {doc_id}.")
            row = base[int(doc_id.removeprefix("doc-"))]
            if (row["type"] != "question" or step["anchor"] not in row["text"]
                    or stems[normalize(row["question"])[0]] != 1):
                raise ValueError(f"Expected unique archived exam evidence for {doc_id}.")
            evidence[doc_id] = {
                **{key: row[key] for key in ("year", "exam", "qno", "source")},
                "text_sha256": digest(row["text"].encode()),
            }

    previous_suites = (*PREVIOUS_SUITES, ("cross_document/cases.json", "cases"),
                       ("long_context_real/cases.json", "cases"), ("refusal_hallucination/cases.json", "cases"))
    previous = [
        {"id": entry["id"], "type": "question", "source": path,
         "question": entry.get("stem") or entry.get("query") or entry["problem"]}
        for path, key in previous_suites for entry in read_json(EVAL / path)[key]
    ]
    examples = [{"id": ex["id"], "type": "question", "source": "knowledge/example", "question": ex["stem"]}
                for ex in examples]
    overlap = nearest_matches([{"id": c["id"], "stem": c["problem"]} for c in cases], base + previous + examples)
    if any(not record["accepted"] for record in overlap):
        raise ValueError("A new question overlaps a corpus or previously evaluated question.")
    write_json(OUT / "audit.json", {"cases_sha256": digest(CASES.read_bytes()), "evidence": evidence, "overlap": overlap})


def live(suite, audit_only):
    raw, base = load_corpus()
    additions, refs, examples = load_knowledge(len(base))
    knowledge = read_json(EVAL / "teaching_knowledge" / "knowledge_manifest.json")
    if digest(raw) != knowledge["base_corpus_sha256"] or refs != knowledge["added"]:
        raise ValueError("The existing corpus differs from the knowledge manifest.")
    audit(suite, base, examples)
    if audit_only:
        return

    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, DEEPSEEK_API_KEY, DEEPSEEK_MODEL, EMBEDDING_PRECISION, TOP_K

    previous = read_json(ACCEPTANCE)["settings"]
    index_hashes = {"v1": knowledge["base_corpus_sha256"], "current": knowledge["corpus_sha256"]}
    if not DEEPSEEK_API_KEY or CHROMA_DIR.name != SUPPLEMENTED_INDEX or index_hashes != previous["index_sha256"]:
        raise ValueError("Use the paired acceptance's existing indexes and model credentials.")
    if (DEEPSEEK_MODEL, EMBEDDING_PRECISION, TOP_K) != (
        previous["model_requested"], previous["embedding_precision"], previous["v1_global_top_k"],
    ):
        raise ValueError("Model, encoding precision or v1 top-k differs from paired acceptance.")
    for arm, index in (("v1", CHROMA_DIR.with_name(ORIGINAL_INDEX)), ("current", CHROMA_DIR)):
        expected = {"corpus_sha256": index_hashes[arm], "embedding_precision": EMBEDDING_PRECISION}
        if read_json(index / "evaluation_manifest.json") != expected:
            raise ValueError(f"The existing {arm} index does not match its manifest.")
    sources = {name: digest((ROOT / name).read_bytes()) for name in previous["source_sha256"]}
    if sources != previous["source_sha256"]:
        raise ValueError("Production code differs from the verified v2.0 acceptance.")

    settings = {
        "cases_sha256": digest(CASES.read_bytes()), "index_sha256": index_hashes, "source_sha256": sources,
        "model_requested": DEEPSEEK_MODEL, "temperature": previous["temperature"],
        "embedding_precision": EMBEDDING_PRECISION, "v1_global_top_k": TOP_K, "sympy": False, "serial": True,
    }
    requests = [
        {"id": c["id"], "problem": c["problem"], "category": "step_citation", "mode": "explain",
         "turns": [{"query": suite["prompt_suffix"], "level": 3}]}
        for c in suite["cases"]
    ]
    compare(requests, base, additions, settings, CHROMA_DIR, OUT, inspect_messages=inspect_messages,
            allow_response_errors=True)


def fraction(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def summarize(totals):
    tp, fp, fn = (totals[key] for key in ("tp", "fp", "fn"))
    return {
        **totals, "precision": fraction(tp, tp + fp), "recall": fraction(tp, tp + fn),
        "f1": fraction(2 * tp, 2 * tp + fp + fn),
        "supported_citation_fraction": fraction(tp + totals["direct_but_outside_gold"], tp + fp),
        "citation_recall_given_retrieval": fraction(tp, totals["gold_retrieved"]),
        "recall_on_shared_retrieved_gold": fraction(totals["shared_retrieved_tp"], totals["shared_retrieved_gold"]),
    }


def citation_pairs(reviewed, available):
    pairs = {}
    for citation in reviewed:
        pair = (citation["step"], citation["evidence_id"])
        if (pair in pairs or pair[0] not in {"A", "B", "C", "unassigned"}
                or citation["support"] not in SUPPORT_LABELS or not citation["note"]):
            raise ValueError(f"Invalid citation annotation: {citation}.")
        if citation["support"] == "direct" and pair[1] not in available:
            raise ValueError(f"A direct citation must be in the actual prompt: {citation}.")
        pairs[pair] = citation["support"]
    return pairs


def points(gold, present_gold, shared, predictions, *, displayed=True):
    hits = {pair for pair in gold if predictions.get(pair) == "direct"}
    extra = predictions.keys() - hits
    missing = []
    for step, doc_id in sorted(gold - hits):
        if (step, doc_id) not in present_gold:
            reason = "not_retrieved"
        elif not displayed:
            reason = "not_displayed"
        elif (step, doc_id) in predictions:
            reason = "cited_but_incorrectly_used"
        else:
            reason = "retrieved_without_correct_step_citation"
        missing.append({"step": step, "evidence_id": doc_id, "reason": reason})
    totals = Counter({
        "tp": len(hits), "fp": len(extra), "fn": len(missing),
        "gold": len(gold), "gold_retrieved": len(present_gold),
        "shared_retrieved_gold": len(shared), "shared_retrieved_tp": len(hits & shared),
        "direct_but_outside_gold": sum(predictions[pair] == "direct" for pair in extra),
        "fn_not_retrieved": 0, "fn_not_displayed": 0, "fn_cited_but_incorrectly_used": 0,
        "fn_retrieved_without_correct_step_citation": 0,
    })
    totals.update(f"fn_{m['reason']}" for m in missing)
    return totals, missing


def scores_by_attempt(cases, results, by_id, *, first_pass, arms=ARMS):
    totals = {arm: Counter() for arm in arms}
    case_rows = []
    for case in cases:
        key = case["id"]
        gold = {(s["id"], s["evidence_id"]) for s in case["steps"]}
        references, reviews = {}, by_id[key]["arms"]
        displayed = {}
        for arm in arms:
            response, = results["items"][key]["arms"][arm]
            previous_failures = response.get("failed_attempts", [])
            attempt = previous_failures[0] if first_pass and previous_failures else response
            displayed[arm] = attempt.get("status") == "ok"
            if not attempt["completions"]:
                references[arm] = set()
                continue
            reference_text = attempt["completions"][-1]["input_audit"]["reference_context"]
            prompt_headers = REFERENCE_HEADER.findall(reference_text)
            candidate_ids = [chunk["id"] for chunk in response["retrieved"]]
            if arm != "v1":
                if attempt is response and prompt_headers != candidate_ids:
                    raise ValueError(f"Candidate trace and actual prompt differ for {key} {arm}.")
                candidate_ids = prompt_headers
            elif (len(prompt_headers) != len(candidate_ids)
                  or (attempt is not response
                      and reference_text != response["completions"][-1]["input_audit"]["reference_context"])):
                raise ValueError(f"Candidate trace and actual prompt differ for {key} {arm}.")
            references[arm] = set(candidate_ids)
        shared = {pair for pair in gold if all(pair[1] in ids for ids in references.values())}

        row = {"id": key, "arms": {}}
        for arm in arms:
            present_gold = {pair for pair in gold if pair[1] in references[arm]}
            reviewed = reviews[arm]["citations"] if displayed[arm] else []
            annotations = citation_pairs(reviewed, references[arm])
            counts, missing = points(gold, present_gold, shared, annotations, displayed=displayed[arm])
            counts["display_failures"] = int(not displayed[arm])
            totals[arm].update(counts)
            row["arms"][arm] = {
                **summarize(counts), "missed": missing,
                "answer_correct": displayed[arm] and reviews[arm]["answer_correct"],
            }
        case_rows.append(row)
    return {"arms": {arm: summarize(total) for arm, total in totals.items()}, "cases": case_rows}


def score(suite):
    results = read_json(RESPONSES)
    review = read_json(REVIEW)
    cases_sha = digest(CASES.read_bytes())
    if (review["cases_sha256"] != cases_sha or results["settings"]["cases_sha256"] != cases_sha
            or review["responses_sha256"] != digest(RESPONSES.read_bytes())):
        raise ValueError("The citation annotations do not match these cases and responses.")
    by_id = {row["id"]: row for row in review["items"]}
    if len(by_id) != len(review["items"]) or by_id.keys() != {c["id"] for c in suite["cases"]}:
        raise ValueError("Review must cover every case exactly once.")
    write_json(OUT / "metrics.json", {
        "cases_sha256": cases_sha, "metric": "micro over (case, semantic step, document ID)",
        "first_pass": scores_by_attempt(suite["cases"], results, by_id, first_pass=True),
        "after_retry": scores_by_attempt(suite["cases"], results, by_id, first_pass=False),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--audit-only", action="store_true")
    modes.add_argument("--score", action="store_true")
    args = parser.parse_args()
    suite = read_json(CASES)
    if args.score:
        score(suite)
    else:
        live(suite, args.audit_only)
