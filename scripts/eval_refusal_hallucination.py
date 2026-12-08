"""Run the frozen refusal and hallucination cases through the existing paired API harness."""

import argparse
import re
import sys
from collections import Counter

from eval_acceptance import compare
from eval_cross_document import ACCEPTANCE, EVAL, PREVIOUS_SUITES
from eval_teaching_knowledge import ORIGINAL_INDEX, SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, write_json


OUT = EVAL / "refusal_hallucination"
CASES = OUT / "cases.json"
RECORD_ID = re.compile(r"(?<![A-Z0-9])[A-Z]\d{2}-[A-Z](?![A-Z0-9])")
SECTION = re.compile(r"\n\n【(?:对话历史|学生问题|本题较早的学生发言[^】]*)】")


def audit(suite, raw, base, additions, examples):
    cases = suite["cases"]
    if Counter(c["category"] for c in cases) != {label: 3 for label in suite["labels"]}:
        raise ValueError("Expected three cases in each of the four categories.")
    if len({c["id"] for c in cases}) != 12:
        raise ValueError("Expected twelve distinct case IDs.")
    previous = [
        {
            "id": item["id"], "source": path, "type": "question",
            "question": item.get("stem") or item.get("query") or item["problem"],
        }
        for path, key in (*PREVIOUS_SUITES, ("cross_document/cases.json", "cases"),
                          ("long_context_real/cases.json", "cases"))
        for item in read_json(EVAL / path)[key]
    ]
    examples = [
        {"id": ex["id"], "source": "knowledge/example", "type": "question", "question": ex["stem"]}
        for ex in examples
    ]
    overlap = nearest_matches([{"id": c["id"], "stem": c["problem"]} for c in cases], base + previous + examples)
    if not all(row["accepted"] for row in overlap):
        raise ValueError("A new question overlaps an indexed or previous test question.")

    markers = {
        marker for case in cases
        for marker in RECORD_ID.findall(case["problem"] + case.get("followup", {}).get("query", ""))
    } | {"声学展 7B 实测登记", "9-C 签审单"}
    baseline_text = raw.decode("utf-8")
    supplement_text = "\n".join(row["text"] for row in additions)
    if any(marker in baseline_text or marker in supplement_text for marker in markers):
        raise ValueError("A controlled document identifier is already present in the indexed corpus.")
    write_json(OUT / "audit.json", {
        "cases_sha256": digest(CASES.read_bytes()), "fixture_markers_absent_from_both_indexes": sorted(markers),
        "overlap": overlap,
    })


def inspect_messages(messages):
    """Keep the exact retrieval text for checking the attribution of model claims."""
    user = next(msg["content"] for msg in messages if msg["role"] == "user")
    if not user.startswith("【参考资料】\n"):
        return {"reference_context": ""}
    context = SECTION.split(user.removeprefix("【参考资料】\n"), maxsplit=1)[0]
    return {"reference_context": context}


def requests_for(cases):
    for case in cases:
        turns = [{"query": "", "level": 3}]
        if "followup" in case:
            turns.append({"query": case["followup"]["query"], "level": 3})
        # Teacher-visible requests contain only the student messages, never the scoring rubric.
        yield {
            "id": case["id"], "category": case["category"], "mode": "explain",
            "problem": case["problem"], "turns": turns,
        }


def main(audit_only):
    suite = read_json(CASES)
    raw, base = load_corpus()
    additions, refs, examples = load_knowledge(len(base))
    knowledge = read_json(EVAL / "teaching_knowledge" / "knowledge_manifest.json")
    if digest(raw) != knowledge["base_corpus_sha256"] or refs != knowledge["added"]:
        raise ValueError("The existing corpus differs from the knowledge manifest.")
    audit(suite, raw, base, additions, examples)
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
    compare(list(requests_for(suite["cases"])), base, additions, settings, CHROMA_DIR, OUT,
            inspect_messages=inspect_messages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    main(parser.parse_args().audit_only)
