"""Replay CT-03 with only the missing stratum inputs and check three other original cases."""

import argparse
import sys
from pathlib import Path

from eval_conditional_groups import EVAL, OUT as CONDITIONAL, TEACHING_FILE, load_cases
from eval_stepwise_teaching import compare
from eval_teaching_knowledge import SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, write_json


OUT = EVAL / "stratified_sampling_followup"
BASELINE = CONDITIONAL / "citation_scope" / "responses.json"
FOLLOWUP = OUT / "followup.json"
TARGETS = ("CT-03", "CT-04", "CT-06", "RH-09")


def replay_requests():
    original_cases, _, _, _, _ = load_cases()
    by_id = {c["id"]: c for c in original_cases}
    earlier = read_json(BASELINE)
    previous = {key: earlier["items"][key]["stepwise"][0] for key in TARGETS}
    for key, row in previous.items():
        if by_id[key]["problem"] != row["query"]:
            raise ValueError(f"The original student message changed for {key}.")
    supplement = read_json(FOLLOWUP)
    if supplement["case_id"] != "CT-03":
        raise ValueError("The frozen supplement must apply to CT-03.")
    cases = [by_id[key] for key in TARGETS]
    cases[0]["turns"] = [*cases[0]["turns"], {"level": 3, "query": supplement["student_message"]}]
    return cases, earlier, previous, supplement


def main(audit_only, output):
    cases, earlier, previous, supplement = replay_requests()
    raw, base = load_corpus()
    additions, refs, _ = load_knowledge(len(base))
    knowledge = read_json(EVAL / "teaching_knowledge" / "knowledge_manifest.json")
    if digest(raw) != knowledge["base_corpus_sha256"] or refs != knowledge["added"]:
        raise ValueError("Corpus differs from the audited snapshot.")
    supplied = supplement["supplied_data"]
    source = base[int(supplement["source_evidence_id"].removeprefix("doc-"))]
    if (str(source["year"]), str(source["qno"])) != ("2015", "4") or any(
        str(supplied[key]) not in source["question"] for key in ("stratum", "population", "sample")
    ):
        raise ValueError("The frozen student supplement differs from the archived source.")
    if audit_only:
        print("Verified the original queries and the two supplied stratum counts.")
        return

    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, DEEPSEEK_API_KEY, DEEPSEEK_MODEL, EMBEDDING_PRECISION

    baseline = earlier["settings"]
    index = {"corpus_sha256": knowledge["corpus_sha256"], "embedding_precision": EMBEDDING_PRECISION}
    if (not DEEPSEEK_API_KEY or CHROMA_DIR.name != SUPPLEMENTED_INDEX
            or read_json(CHROMA_DIR / "evaluation_manifest.json") != index
            or any(baseline[key] != value for key, value in index.items())
            or DEEPSEEK_MODEL != baseline["model_requested"]):
        raise ValueError("Use the existing supplemented index and the same model configuration.")
    sources = {name: digest((ROOT / name).read_bytes()) for name in baseline["source_sha256"]}
    changed = {name for name, old in baseline["source_sha256"].items() if sources[name] != old}
    if changed - {TEACHING_FILE, "src/rag/generator.py"}:
        raise ValueError("Production code outside the teaching path differs from the baseline.")
    settings = {
        **index, "retrieval": "hybrid", "model_requested": DEEPSEEK_MODEL, "temperature": baseline["temperature"],
        "sympy": False, "source_sha256": sources, "baseline_responses_sha256": digest(BASELINE.read_bytes()),
        "followup_sha256": digest(FOLLOWUP.read_bytes()), "supplement_source_sha256": digest(source["text"].encode()),
    }
    result = compare(cases, base + additions, settings, variants=("stepwise",), result_path=output / "responses.json")
    if result["model_returned"] != earlier["model_returned"]:
        raise ValueError("The actual model differs from the original run.")

    comparisons = {}
    for key, old in previous.items():
        rows = result["items"][key]["stepwise"]
        first = rows[0]
        if (first["query"], first["retrieved_evidence_ids"]) != (old["query"], old["retrieved_evidence_ids"]):
            raise ValueError(f"The original query or retrieval order changed for {key}.")
        comparisons[key] = {"before": old, "after": rows}
    write_json(output / "comparison.json", {"settings": settings, "cases": comparisons})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.audit_only, args.output_dir)
