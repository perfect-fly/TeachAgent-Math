"""Compare v1 and v2 on frozen questions requiring two different documents."""

import argparse
import re
import sys
from collections import Counter

from eval_acceptance import ARMS, compare
from eval_teaching_knowledge import ORIGINAL_INDEX, SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, normalize, write_json

EVAL = ROOT / "data" / "eval"
OUT = EVAL / "cross_document"
CASES = OUT / "cases.json"
ACCEPTANCE = EVAL / "v2_final" / "paired_acceptance" / "responses.json"
PREVIOUS_SUITES = (
    ("independent_v1_1/questions.json", "items"),
    ("independent_retrieval/queries.json", "items"),
    ("retrieval_followup/development.json", "items"),
    ("teaching_retrieval/queries.json", "items"),
    ("stepwise_teaching/cases.json", "cases"),
    ("v2_final/paired_acceptance/suite.json", "cases"),
    ("telescoping/cases.json", "new_cases"),
    ("telescoping_substitution/cases.json", "fresh"),
)


def audit(cases, base, examples):
    if len(cases) != 6 or len({case["id"] for case in cases}) != 6:
        raise ValueError("Expected six distinct cases.")
    indexed_stems = Counter(normalize(row["question"])[0] for row in base if row["type"] == "question")
    used_ids = set()
    verified = {}
    for case in cases:
        if len(case["evidence"]) != 2:
            raise ValueError(f"{case['id']} must name two documents.")
        records = []
        for evidence in case["evidence"]:
            doc_id = evidence["id"]
            if doc_id in used_ids or not re.fullmatch(r"doc-\d{6}", doc_id):
                raise ValueError(f"Invalid or repeated evidence ID: {doc_id}")
            row_number = int(doc_id.removeprefix("doc-"))
            if row_number >= len(base):
                raise ValueError(f"Evidence must exist in both indexes: {doc_id}")
            row = base[row_number]
            if (row["type"] != "question" or evidence["anchor"] not in row["question"]
                    or indexed_stems[normalize(row["question"])[0]] != 1):
                raise ValueError(f"Evidence source or unique stem differs: {doc_id}")
            records.append({
                **evidence, "source": row["source"], "year": row["year"], "exam": row["exam"], "qno": row["qno"],
                "text_sha256": digest(row["text"].encode("utf-8")),
            })
            used_ids.add(doc_id)
        if records[0]["source"] == records[1]["source"]:
            raise ValueError(f"{case['id']} must draw facts from distinct source files.")
        verified[case["id"]] = records

    previous = [
        {"id": item["id"], "source": path, "type": "question",
         "question": item.get("stem") or item.get("query") or item["problem"]}
        for path, key in PREVIOUS_SUITES for item in read_json(EVAL / path)[key]
    ]
    knowledge = [{"id": row["id"], "type": "question", "question": row["stem"], "source": "knowledge/example"}
                 for row in examples]
    overlap = nearest_matches([{"id": c["id"], "stem": c["problem"]} for c in cases], base + previous + knowledge)
    write_json(OUT / "audit.json", {
        "cases_sha256": digest(CASES.read_bytes()), "verified_evidence": verified, "overlap": overlap,
    })
    if not all(item["accepted"] for item in overlap):
        raise ValueError("The new questions must pass the original overlap threshold.")


def retrieval_report(cases, responses):
    rows = []
    for case in cases:
        gold = [item["id"] for item in case["evidence"]]
        arms = {}
        for arm in ARMS:
            response, = responses["items"][case["id"]]["arms"][arm]
            candidates = [chunk["id"] for chunk in response["retrieved"]]
            ranks = {key: candidates.index(key) + 1 if key in candidates else None for key in gold}
            arms[arm] = {"ranks": ranks, "found": sum(rank is not None for rank in ranks.values())}
        rows.append({"id": case["id"], "arms": arms})
    totals = {
        arm: {str(count): sum(row["arms"][arm]["found"] == count for row in rows) for count in range(3)}
        for arm in ARMS
    }
    return {"cases": rows, "queries_by_number_of_documents_found": totals}


def main(audit_only):
    suite = read_json(CASES)
    raw, base = load_corpus()
    additions, refs, examples = load_knowledge(len(base))
    manifest = read_json(EVAL / "teaching_knowledge" / "knowledge_manifest.json")
    if digest(raw) != manifest["base_corpus_sha256"] or refs != manifest["added"]:
        raise ValueError("The existing corpus differs from the knowledge manifest.")
    audit(suite["cases"], base, examples)
    if audit_only:
        return

    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, DEEPSEEK_API_KEY, DEEPSEEK_MODEL, EMBEDDING_PRECISION, TOP_K

    previous = read_json(ACCEPTANCE)["settings"]
    index_hashes = {"v1": manifest["base_corpus_sha256"], "current": manifest["corpus_sha256"]}
    if not DEEPSEEK_API_KEY or CHROMA_DIR.name != SUPPLEMENTED_INDEX or index_hashes != previous["index_sha256"]:
        raise ValueError("Use the paired acceptance's existing indexes and model credentials.")
    if (DEEPSEEK_MODEL, EMBEDDING_PRECISION, TOP_K) != (
        previous["model_requested"], previous["embedding_precision"], previous["v1_global_top_k"],
    ):
        raise ValueError("The model, encoding precision or baseline limit differs from paired acceptance.")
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
    # Prepare only the standalone student request, leaving gold IDs and answers on the scoring side.
    requests = [
        {"id": c["id"], "problem": c["problem"], "turns": [{"query": suite["answer_instructions"], "level": 3}],
         "mode": "explain", "category": "cross_document"}
        for c in suite["cases"]
    ]
    compare(requests, base, additions, settings, CHROMA_DIR, OUT)
    results = read_json(OUT / "responses.json")
    write_json(OUT / "retrieval.json", retrieval_report(suite["cases"], results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    main(parser.parse_args().audit_only)
