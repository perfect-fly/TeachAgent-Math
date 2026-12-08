"""Run a frozen held-out comparison using the local Qwen OpenAI-compatible endpoint."""

import argparse
import json
import os
import re
import sys
from collections import Counter
from urllib.request import Request, urlopen

from eval_acceptance import ARMS, compare
from eval_real_long_context import LOCAL_TOKENIZER, THRESHOLD, freeze, message_auditor, packet_for
from eval_refusal_hallucination import inspect_messages
from eval_teaching_knowledge import ORIGINAL_INDEX, SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, normalize, write_json

EVAL = ROOT / "data" / "eval"
OUT = EVAL / "open_backend"
CASES = OUT / "cases.json"
ALIAS = "qwen3-4b-instruct-2507-q4_k_m"
MODEL_SHA256 = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
TARGET_PACKET_TOKENS = 39_500  # BGE packing budget; actual Qwen tokens are read from API usage.
CITATION_CATEGORIES = {"rewrite", "cross_document"}
BEHAVIOR_CATEGORIES = {"complete", "missing_condition", "missing_source", "conflict_resolved", "conflict_unresolved"}
FIXTURE_IDS = ("PZV-6N", "ROZ-KM-702", "TRK-8Q", "TRK-8R", "VBN-4F", "VBN-4G")
FROZEN = {"cases.json", "queries.json", "questions.json", "development.json", "followups.json", "evidence_labels.json"}


def history_items(value, path):
    if isinstance(value, dict):
        stem = value.get("problem") or value.get("stem") or value.get("query")
        if isinstance(stem, str) and stem.strip():
            yield {"type": "question", "id": value.get("id"), "source": path, "question": stem}
        for child in value.values():
            yield from history_items(child, path)
    elif isinstance(value, list):
        for child in value:
            yield from history_items(child, path)


def freeze_json(path, value):
    freeze(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def prepare(suite, raw, base, additions, examples):
    from tokenizers import Tokenizer

    cases = suite["cases"]
    if len(cases) != len({case["id"] for case in cases}):
        raise ValueError("Duplicate evaluation IDs.")
    history = []
    old_evidence = set()
    for path in sorted(EVAL.rglob("*.json")):
        if path.name not in FROZEN or OUT in path.parents:
            continue
        source = path.relative_to(ROOT).as_posix()
        content = path.read_text(encoding="utf-8")
        history.extend(history_items(json.loads(content), source))
        old_evidence.update(re.findall(r"doc-\d{6}", content))
    history.extend({"type": "question", "id": ex["id"], "source": "knowledge/example", "question": ex["stem"]}
                   for ex in examples)
    new_questions = [{"id": c["id"], "stem": c["problem"]} for c in cases if c["category"] != "rewrite"]
    rewrites = [{"id": c["id"], "stem": c["problem"]} for c in cases if c["category"] == "rewrite"]
    new_audit = nearest_matches(new_questions, base + additions + history)
    rewrite_audit = nearest_matches(rewrites, history)
    if not all(item["accepted"] for item in new_audit + rewrite_audit):
        failed = [item for item in new_audit + rewrite_audit if not item["accepted"]]
        raise ValueError(f"Question overlaps the earlier evaluation or indexed text: {failed}")

    def document(doc_id):
        return base[int(doc_id.removeprefix("doc-"))]

    evidence_by_case, used = {}, set()
    for case in cases:
        ids = [*case.get("sources", {}).values(), *(a["id"] for a in case.get("anchors", []))]
        if old_evidence.intersection(ids) or used.intersection(ids):
            raise ValueError(f"Previously labeled evidence in {case['id']}.")
        used.update(ids)
        docs = [document(doc_id) for doc_id in ids]
        if len(docs) != len({doc["source"] for doc in docs}) or any(doc["type"] != "question" for doc in docs):
            raise ValueError(f"Expected distinct exam files in {case['id']}.")
        if docs:
            evidence_by_case[case["id"]] = [
                {"id": doc_id, **{key: doc[key] for key in ("year", "exam", "qno", "source")},
                 "text_sha256": digest(doc["text"].encode())}
                for doc_id, doc in zip(ids, docs, strict=True)
            ]
        for anchor in case.get("anchors", []):
            if anchor["fingerprint"] not in document(anchor["id"])["text"]:
                raise ValueError(f"Missing text anchor in {anchor['id']}.")

    corpus_text = raw.decode("utf-8") + "\n".join(row["text"] for row in additions)
    if any(name in corpus_text for name in FIXTURE_IDS):
        raise ValueError("A synthetic record was found in the indexes.")
    case_sha = digest(CASES.read_bytes())
    audit = {"cases_sha256": case_sha, "earlier_utterances_compared": len(history), "new_tasks": new_audit,
             "rewrites_vs_earlier_utterances": rewrite_audit, "sources": evidence_by_case,
             "synthetic_records_absent": list(FIXTURE_IDS)}
    freeze_json(OUT / "audit.json", audit)

    tokenizer = Tokenizer.from_file(str(LOCAL_TOKENIZER))
    tokenizer.no_truncation()
    excluded = {normalize(document(doc_id)["question"])[1] for doc_id in used | old_evidence
                if int(doc_id.removeprefix("doc-")) < len(base) and document(doc_id).get("question")}
    packets = {}
    manifest = {"cases_sha256": case_sha, "corpus_sha256": digest(raw),
                "packet_target_bge_tokens_approx": TARGET_PACKET_TOKENS, "packets": []}
    for case in (item for item in cases if item["category"] == "long"):
        packet, spec = packet_for(case, base, excluded, tokenizer, target_tokens=TARGET_PACKET_TOKENS)
        freeze(OUT / spec["file"], packet.encode())
        packets[case["id"]] = packet
        manifest["packets"].append(spec)
    freeze_json(OUT / "packet_manifest.json", manifest)
    return packets, manifest


def make_requests(suite, packets):
    requests = []
    for case in suite["cases"]:
        category = case["category"]
        suffix = suite["instructions"]["behavior" if category in BEHAVIOR_CATEGORIES else category]
        request = {"id": case["id"], "category": category, "problem": case["problem"], "mode": "explain",
                   "turns": [{"query": suffix, "level": 3}]}
        if "followup" in case:
            request["turns"].append({"query": case["followup"]["query"], "level": 3})
        if category == "long":
            request["initial_history"] = [{"role": "user", "content": packets[case["id"]]},
                                          {"role": "assistant", "content": "已收到资料包。"}]
        requests.append(request)
    return requests


def make_inspector(requests, packets, manifest):
    inspect_packet = message_auditor([entry for entry in requests if entry["category"] == "long"], packets, manifest)

    def inspect(messages):
        record = inspect_messages(messages)
        if packet := inspect_packet(messages):
            record["long_packet"] = packet
        return record

    return inspect


def run(suite, raw, base, additions, references, packets, manifest, port):
    endpoint = f"http://127.0.0.1:{port}/v1"
    os.environ.update(DEEPSEEK_BASE_URL=endpoint, DEEPSEEK_MODEL=ALIAS, DEEPSEEK_API_KEY="local-eval",
                      GENERATION_TIMEOUT="900")
    with urlopen(Request(endpoint + "/models", headers={"Authorization": "Bearer local-eval"}), timeout=15) as response:
        models = json.load(response)["data"]
    if [model["id"] for model in models] != [ALIAS]:
        raise ValueError("The local endpoint did not advertise the pinned Qwen alias.")
    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, EMBEDDING_PRECISION, GENERATION_TIMEOUT, TOP_K

    recorded = read_json(EVAL / "teaching_knowledge" / "knowledge_manifest.json")
    if CHROMA_DIR.name != SUPPLEMENTED_INDEX or digest(raw) != recorded["base_corpus_sha256"] or references != recorded["added"]:
        raise ValueError("Use the existing paired indexes and knowledge snapshot.")
    hashes = {"v1": recorded["base_corpus_sha256"], "current": recorded["corpus_sha256"]}
    for arm, path in (("v1", CHROMA_DIR.with_name(ORIGINAL_INDEX)), ("current", CHROMA_DIR)):
        snapshot = {"corpus_sha256": hashes[arm], "embedding_precision": EMBEDDING_PRECISION}
        if read_json(path / "evaluation_manifest.json") != snapshot:
            raise ValueError(f"Recorded index or embedding precision differs for {arm}.")
    requests = make_requests(suite, packets)
    inspect = make_inspector(requests, packets, manifest)
    previous = read_json(EVAL / "ct02_geometry" / "responses.json")["settings"]
    sources = {name: digest((ROOT / name).read_bytes()) for name in previous["source_sha256"]}
    changed = {name for name, sha in sources.items() if sha != previous["source_sha256"][name]}
    if changed != {"config.py", "src/rag/generator.py"} or hashes != previous["index_sha256"]:
        raise ValueError("Production or index hashes differ from the accepted build.")
    setup = read_json(OUT / "backend.json")
    if setup["model_sha256"] != MODEL_SHA256:
        raise ValueError("Unexpected model artifact.")
    settings = {"cases_sha256": digest(CASES.read_bytes()), "packet_manifest_sha256": digest((OUT / "packet_manifest.json").read_bytes()),
                "source_sha256": sources, "index_sha256": hashes, "embedding_precision": EMBEDDING_PRECISION,
                "v1_global_top_k": TOP_K, "model_requested": ALIAS, "temperature": 0.3, "sympy": False,
                "serial": True, "generation_timeout_seconds": GENERATION_TIMEOUT, "backend": setup}
    compare(requests, base, additions, settings, CHROMA_DIR, OUT,
            inspect_messages=inspect, allow_response_errors=True, record_completion_text=True)


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def score(suite, *, output_dir=OUT, arms=ARMS):
    results = read_json(output_dir / "responses.json")
    manual = read_json(output_dir / "review.json")
    sha = digest((output_dir / "responses.json").read_bytes())
    if manual["responses_sha256"] != sha or results["settings"]["cases_sha256"] != digest(CASES.read_bytes()):
        raise ValueError("The response or case file differs from the annotated run.")
    marks = {(r["id"], r["arm"], r["turn"]): r for r in manual["items"]}
    cases = {item["id"]: item for item in suite["cases"]}
    packet_specs = {item["id"]: item for item in read_json(OUT / "packet_manifest.json")["packets"]}
    totals, rows = {}, []
    seen = set()
    for arm in arms:
        summary = {}
        citations = Counter()
        for case_id, item in results["items"].items():
            case = cases[case_id]
            category = case["category"]
            group = summary.setdefault(category, Counter())
            for row in item["arms"][arm]:
                key = (case_id, arm, row["turn"])
                checked = marks[key]
                seen.add(key)
                displayed = row["status"] == "ok"
                attempts = row.get("failed_attempts", [])
                first_displayed = displayed and not attempts and row.get("format_attempts", 1) == 1
                group.update(turns=1, displayed=int(displayed), first_displayed=int(first_displayed),
                             math_scored=int(checked["math_correct"] is not None), math_correct=int(checked["math_correct"] is True),
                             behavior_pass=int(checked["behavior_ok"] is True), behavior_scored=int(checked["behavior_ok"] is not None),
                             unsupported_citations=int(bool(checked["unsupported_citations"])),
                             invented_conditions=int(bool(checked["invented_conditions"])),
                             fabricated_sources=int(bool(checked["fabricated_sources"])),
                             hallucination_turns=int(any(checked[name] for name in ("unsupported_citations", "invented_conditions", "fabricated_sources"))))
                stats = {"id": case_id, "arm": arm, "turn": row["turn"], "category": category, "status": row["status"]}
                if category in CITATION_CATEGORIES:
                    candidates = [doc["id"] for doc in row["retrieved"]]
                    gold = set(case["sources"].items())
                    ranks = {step: candidates.index(doc_id) + 1 if doc_id in candidates else None for step, doc_id in gold}
                    group.update(evidence_found=sum(rank is not None for rank in ranks.values()), evidence_total=len(gold),
                                 all_evidence_found=int(all(rank is not None for rank in ranks.values())))
                    predicted = {(c["step"], c["id"]): c["supported"] for c in checked["citations"]}
                    if any(supported and doc not in candidates for (_, doc), supported in predicted.items()):
                        raise ValueError(f"A supported retrieved reference is absent from the response context: {key}.")
                    hits = sum(pair in gold and supported for pair, supported in predicted.items())
                    counts = {"tp": hits, "fp": len(predicted) - hits, "fn": len(gold) - hits}
                    citations.update(counts)
                    stats.update(evidence_ranks=ranks, **counts)
                if category == "long":
                    anchor_results = checked["anchors"]
                    spec = packet_specs[case_id]
                    attempts = [*row.get("failed_attempts", []), row]
                    completions = []
                    for attempt in attempts:
                        for completion in attempt["completions"]:
                            info = completion["input_audit"]["long_packet"]
                            if info["packet_sha256"] != spec["sha256"] or info["packet_occurrences"] != 1:
                                raise ValueError(f"Packet is incomplete or repeated in {key}.")
                            completions.append({"prompt_tokens": completion["prompt_tokens"],
                                                "finish_reason": completion.get("finish_reason"), "positions": info["anchors"]})
                    over_threshold = bool(completions) and all(c["prompt_tokens"] > THRESHOLD for c in completions)
                    group.update(over_32k=int(over_threshold), located=sum(a["located"] for a in anchor_results),
                                 used=sum(a["used"] for a in anchor_results), anchor_total=len(spec["anchors"]))
                    stats.update(over_32k=over_threshold, completions=completions)
                rows.append(stats)
        tp, fp, fn = (citations[key] for key in ("tp", "fp", "fn"))
        totals[arm] = {"groups": summary, "citations": {"tp": tp, "fp": fp, "fn": fn,
                                                       "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
                                                       "f1": ratio(2 * tp, 2 * tp + fp + fn)}}
    if seen != marks.keys() or len(seen) != len(manual["items"]):
        raise ValueError("One manual annotation per paired turn is required.")
    write_json(output_dir / "metrics.json", {"responses_sha256": sha, "arms": totals, "rows": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "score"))
    parser.add_argument("--port", default=8124, type=int)
    args = parser.parse_args()
    suite = read_json(CASES)
    if args.action == "score":
        score(suite)
        return
    raw, base = load_corpus()
    additions, references, examples = load_knowledge(len(base))
    packets, manifest = prepare(suite, raw, base, additions, examples)
    if args.action == "run":
        run(suite, raw, base, additions, references, packets, manifest, args.port)
    else:
        print(f"Frozen {len(suite['cases'])} held-out cases with {len(packets)} exam packets.")


if __name__ == "__main__":
    main()
