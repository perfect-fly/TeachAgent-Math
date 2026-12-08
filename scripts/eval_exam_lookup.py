"""Evaluate the shipped exam lookup via the ordinary chat retrieval path."""

import argparse
import json
import os
import sys
from urllib.request import Request, urlopen

from eval_acceptance import compare
from eval_open_backend import FROZEN, history_items
from eval_refusal_hallucination import inspect_messages
from eval_teaching_knowledge import SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, write_json

EVAL = ROOT / "data" / "eval"
BASE = EVAL / "open_backend"
OUT = EVAL / "exam_lookup"


def prepare(raw, corpus, examples):
    baseline = read_json(BASE / "cases.json")
    previous = read_json(BASE / "responses.json")
    old = [{**case, "category": "retained"} for case in baseline["cases"] if case["category"] == "cross_document"]
    new = read_json(OUT / "new_cases.json")["cases"]
    if digest((BASE / "cases.json").read_bytes()) != previous["settings"]["cases_sha256"]:
        raise ValueError("The baseline cases changed.")
    if len({c["id"] for c in old + new}) != 8 or digest(raw) != previous["settings"]["index_sha256"]["v1"]:
        raise ValueError("Unexpected case IDs or archived corpus.")
    history = []
    for path in sorted(EVAL.rglob("*.json")):
        if path.name in FROZEN and OUT not in path.parents:
            history.extend(history_items(read_json(path), path.relative_to(ROOT).as_posix()))
    history.extend({"type": "question", "id": ex["id"], "source": "knowledge/example", "question": ex["stem"]}
                   for ex in examples)
    overlap = nearest_matches([{"id": c["id"], "stem": c["problem"]} for c in new], corpus + history)
    if any(not row["accepted"] for row in overlap):
        raise ValueError(f"An added question repeats a corpus or evaluation question: {overlap}")
    suffix = baseline["instructions"]["cross_document"]
    for case in old:
        query = "\n\n".join((case["problem"], suffix))
        if any(rows[0]["query"] != query for rows in previous["items"][case["id"]]["arms"].values()):
            raise ValueError(f"Original question changed: {case['id']}.")
    cases = old + new
    write_json(OUT / "audit.json", {"corpus_sha256": digest(raw), "overlap": overlap, "cases": cases})
    requests = [{**case, "mode": "explain", "turns": [{"query": suffix, "level": 3}]} for case in cases]
    return requests, previous


def live(requests, previous, base, additions, refs, *, output_dir=OUT, baseline_path=BASE / "responses.json",
         expected_changes=frozenset({"src/rag/retriever.py", "src/rag/generator.py"})):
    endpoint = "http://127.0.0.1:8124/v1"
    old = previous["settings"]
    local_model = old["model_requested"]
    with urlopen(Request(endpoint + "/models", headers={"Authorization": "Bearer local-eval"}), timeout=15) as reply:
        if [model["id"] for model in json.load(reply)["data"]] != [local_model]:
            raise ValueError("The local model differs from the prior run.")
    os.environ.update(DEEPSEEK_BASE_URL=endpoint, DEEPSEEK_MODEL=local_model, DEEPSEEK_API_KEY="local-eval",
                      GENERATION_TIMEOUT="900")
    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, EMBEDDING_PRECISION, TOP_K

    before = read_json(EVAL / "teaching_knowledge" / "knowledge_manifest.json")
    if (CHROMA_DIR.name != SUPPLEMENTED_INDEX or before["added"] != refs
            or read_json(CHROMA_DIR / "evaluation_manifest.json") != {
                "corpus_sha256": old["index_sha256"]["current"], "embedding_precision": EMBEDDING_PRECISION}
            or (EMBEDDING_PRECISION, TOP_K) != (old["embedding_precision"], old["v1_global_top_k"])):
        raise ValueError("Use the frozen supplemented index and encoding settings.")
    prior_hashes = read_json(baseline_path)["settings"]["source_sha256"]
    hashes = {key: digest((ROOT / key).read_bytes()) for key in sorted(prior_hashes.keys() | expected_changes)}
    changed = {key for key in hashes if hashes[key] != prior_hashes.get(key)}
    if changed != expected_changes:
        raise ValueError(f"Unexpected product code changes: {changed}")
    hashes["src/rag/exam_lookup.py"] = digest((ROOT / "src/rag/exam_lookup.py").read_bytes())
    settings = {"audit_sha256": digest((output_dir / "audit.json").read_bytes()),
                "previous_responses_sha256": digest(baseline_path.read_bytes()),
                "source_sha256": hashes, "index_sha256": old["index_sha256"], "backend": old["backend"],
                "model_requested": local_model, "temperature": old["temperature"], "sympy": False}
    compare(requests, base, additions, settings, CHROMA_DIR, output_dir, inspect_messages=inspect_messages,
            allow_response_errors=True, arms=("current",), record_completion_text=True)


def score():
    r = read_json(OUT / "responses.json")
    marks = read_json(OUT / "review.json")
    sha = digest((OUT / "responses.json").read_bytes())
    if marks["responses_sha256"] != sha or r["settings"]["audit_sha256"] != digest((OUT / "audit.json").read_bytes()):
        raise ValueError("The reviewed output or audit changed.")
    cases = read_json(OUT / "audit.json")["cases"]
    opinions = {item["id"]: item for item in marks["items"]}
    rows = []
    for case in cases:
        key = case["id"]
        result, = r["items"][key]["arms"]["current"]
        item = opinions[key]
        picked = [doc["id"] for doc in result["retrieved"]]
        gold = [doc for doc in case["sources"].values() if doc is not None]
        visible_ids = {part for part in picked if any(part in c["input_audit"]["reference_context"]
                                                       for c in result["completions"])}
        rows.append({**item, "category": case["category"], "displayed": result["status"] == "ok",
                     "retrieved_in_order": picked, "expected_docs": gold,
                     "correct_documents_in_prompt": sum(doc in visible_ids for doc in gold)})
    groups = {}
    for category in ("retained", "new_complete", "new_partial"):
        group = [row for row in rows if row["category"] == category]
        groups[category] = {"cases": len(group), "document_targets": sum(len(row["expected_docs"]) for row in group),
                            "documents_in_prompt": sum(row["correct_documents_in_prompt"] for row in group),
                            "conditions_correct": sum(sum(row["conditions_correct"].values()) for row in group),
                            "subresults_correct": sum(sum(row["subresults_correct"].values()) for row in group),
                            "step_citations_correct": sum(sum(row["correct_citations"].values()) for row in group),
                            "final_correct": sum(row["final_correct"] is True for row in group),
                            "partial_correct": sum(row.get("partial_correct", False) for row in group)}
    write_json(OUT / "metrics.json", {"responses_sha256": sha, "groups": groups, "rows": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "score"))
    mode = parser.parse_args().mode
    if mode == "score":
        score()
        return
    raw, base = load_corpus()
    additions, refs, examples = load_knowledge(len(base))
    requests, previous = prepare(raw, base, examples)
    if mode == "run":
        live(requests, previous, base, additions, refs)
    else:
        print(f"Audited {len(requests)} cases.")


if __name__ == "__main__":
    main()
