"""Replay the three acceptance cases that needed more information."""

import sys

from eval_acceptance import CASES as ACCEPTANCE_CASES, RESULTS as ACCEPTANCE_RESULTS, load_cases
from eval_stepwise_teaching import compare
from eval_teaching_knowledge import OUT as KNOWLEDGE_RUN
from eval_teaching_knowledge import SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, write_json

OUT = ROOT / "data" / "eval" / "clarification"
FOLLOWUPS = OUT / "followups.json"
RESULTS = OUT / "responses.json"


def main():
    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, DEEPSEEK_API_KEY, DEEPSEEK_MODEL, EMBEDDING_PRECISION

    if not DEEPSEEK_API_KEY or CHROMA_DIR.name != SUPPLEMENTED_INDEX:
        raise ValueError("Use the completed acceptance's supplemented index and DeepSeek configuration.")
    base_raw, base = load_corpus()
    additions, refs, _ = load_knowledge(len(base))
    knowledge = read_json(KNOWLEDGE_RUN / "knowledge_manifest.json")
    old = read_json(ACCEPTANCE_RESULTS)
    if digest(base_raw) != knowledge["base_corpus_sha256"] or refs != knowledge["added"]:
        raise ValueError("The knowledge sources differ from acceptance.")
    corpus_hash = knowledge["corpus_sha256"]
    if read_json(CHROMA_DIR / "evaluation_manifest.json") != {
        "corpus_sha256": corpus_hash, "embedding_precision": EMBEDDING_PRECISION,
    } or old["settings"]["index_sha256"]["current"] != corpus_hash:
        raise ValueError("The index or precision differs from acceptance.")
    retrieval_hashes = {file: digest((ROOT / file).read_bytes()) for file in ("src/rag/retriever.py", "src/rag/hybrid.py")}
    if any(old["settings"]["source_sha256"][file] != value for file, value in retrieval_hashes.items()):
        raise ValueError("The retrieval code differs from acceptance.")
    if old["settings"]["model_requested"] != DEEPSEEK_MODEL or old["settings"]["embedding_precision"] != EMBEDDING_PRECISION:
        raise ValueError("The generation model or embedding precision differs from acceptance.")

    followups = read_json(FOLLOWUPS)
    cases = [{**case, "turns": [case["turns"][0], {"level": 3, "query": followups[case["id"]]["query"]}]}
             for case in load_cases() if case["category"] == "missing"]
    if set(followups) != {case["id"] for case in cases}:
        raise ValueError("Every original missing-information case needs one follow-up.")
    for case in cases:
        original = old["items"][case["id"]]["arms"]["current"][0]["query"]
        if "\n\n".join((case["problem"], case["turns"][0]["query"])) != original:
            raise ValueError(f"Original request differs for {case['id']}.")

    teaching_files = ("src/api/main.py", "src/rag/generator.py", "src/rag/prompts.py", "src/rag/teaching.py")
    settings = {
        "source_cases_sha256": digest(ACCEPTANCE_CASES.read_bytes()), "followups_sha256": digest(FOLLOWUPS.read_bytes()),
        "before_results_sha256": digest(ACCEPTANCE_RESULTS.read_bytes()), "corpus_sha256": corpus_hash,
        "retrieval": "hybrid", "requested_model": DEEPSEEK_MODEL, "temperature": 0.3, "sympy": False,
        "embedding_precision": EMBEDDING_PRECISION, "retrieval_sha256": retrieval_hashes,
        "teaching_sha256": {key: digest((ROOT / key).read_bytes()) for key in teaching_files},
    }
    result = compare(cases, base + additions, settings, variants=("stepwise",), result_path=RESULTS)
    original_models = {part["model"] for item in old["items"].values() for row in item["arms"]["current"] for part in row["completions"]}
    if set(result["model_returned"]) != original_models:
        raise ValueError("Replay resolved to a different model from acceptance.")

    rows = {}
    for case in cases:
        qid = case["id"]
        before = old["items"][qid]["arms"]["current"]
        after = result["items"][qid]["stepwise"]
        for previous, new in zip(before, after):
            if previous["query"] != new["query"] or [doc["id"] for doc in previous["retrieved"]] != new["retrieved_evidence_ids"]:
                raise ValueError(f"The matched retrieval result differs for {qid}, turn {new['turn']}.")
        rows[qid] = {"before_first_answer": before[0]["answer"], "after_question": after[0]["next_question"],
                     "after_first_steps": len(after[0]["steps"]), "followup_answer": after[1]["answer"],
                     "expected_followup": followups[qid]["expected"]}
    write_json(OUT / "comparison.json", {"settings": settings, "items": rows})


if __name__ == "__main__":
    main()
