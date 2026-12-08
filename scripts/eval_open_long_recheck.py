"""Replay the open-model long-context case and verify held-out packets."""

import argparse
import json
import os
import re
import sys
from urllib.request import Request, urlopen

from eval_acceptance import compare
from eval_open_backend import ALIAS, EVAL, FROZEN, MODEL_SHA256, OUT as BASE, freeze_json, history_items
from eval_real_long_context import LOCAL_TOKENIZER, THRESHOLD, freeze, message_auditor, packet_for
from eval_refusal_hallucination import inspect_messages
from eval_teaching_knowledge import SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, normalize, write_json

OUT = EVAL / "open_long_recheck" / "initial"
FRESH = OUT.with_name("fresh")
PACKET_MATCHING = OUT.with_name("packet_matching")
SEQUENCE_RATIOS = OUT.with_name("sequence_ratios")
ORIGINAL = "O-LC-02"


def earlier_cases(*excluded):
    histories, previous_ids = [], set()
    for path in sorted(EVAL.rglob("*.json")):
        if (any(directory in path.parents for directory in excluded)
                or path.name not in FROZEN | {"new_cases.json", "suite.json", "audit.json"}):
            continue
        content = path.read_text(encoding="utf-8")
        histories.extend(history_items(json.loads(content), path.relative_to(EVAL).as_posix()))
        previous_ids.update(re.findall(r"doc-\d{6}", content))
    return histories, previous_ids


def prepare_fresh(raw, base, additions, examples):
    from tokenizers import Tokenizer

    case_file = FRESH / "cases.json"
    cases = read_json(case_file)["cases"]
    histories, previous_ids = earlier_cases(FRESH, SEQUENCE_RATIOS)
    histories.extend({"id": example["id"], "source": "knowledge/example", "type": "question",
                      "question": example["stem"]} for example in examples)
    overlap = nearest_matches([{"id": case["id"], "stem": case["problem"]} for case in cases],
                              base + additions + histories)
    if len({case["id"] for case in cases}) != len(cases) or not all(row["accepted"] for row in overlap):
        raise ValueError("Evaluation questions must be new and use distinct IDs.")
    anchors = [anchor for case in cases for anchor in case["anchors"]]
    ids = {anchor["id"] for anchor in anchors}
    if len(ids) != len(anchors) or ids & previous_ids:
        raise ValueError(f"Previously labeled or duplicated target evidence: {ids & previous_ids}.")
    for anchor in anchors:
        entry = base[int(anchor["id"].removeprefix("doc-"))]
        if entry["type"] != "question" or anchor["fingerprint"] not in entry["text"]:
            raise ValueError(f"Unable to verify source text for {anchor['id']}.")

    tokenizer = Tokenizer.from_file(str(LOCAL_TOKENIZER))
    tokenizer.no_truncation()
    excluded = {normalize(base[index]["question"])[1] for doc in ids
                if (index := int(doc.removeprefix("doc-"))) < len(base)}
    specs = []
    for case in cases:
        packet, spec = packet_for(case, base, excluded, tokenizer, target_tokens=37_600)
        freeze(FRESH / spec["file"], packet.encode("utf-8"))
        specs.append(spec)
    freeze_json(FRESH / "packet_manifest.json", {"cases_sha256": digest(case_file.read_bytes()),
                                                "corpus_sha256": digest(raw), "overlap": overlap,
                                                "target_bge_tokens_approx": 37_600, "packets": specs})


def frozen_requests(packet_dir, cases, manifest, suffix, baseline):
    specs = {item["id"]: item for item in manifest["packets"]}
    packets, requests, selected = {}, [], []
    for case in cases:
        key = case["id"]
        spec = specs[key]
        payload = (packet_dir / spec["file"]).read_bytes()
        if digest(payload) != spec["sha256"]:
            raise ValueError(f"The frozen packet differs: {key}.")
        if baseline is not None:
            saved, = baseline["items"][key]["arms"]["current"]
            if case["problem"] + "\n\n" + suffix != saved["query"]:
                raise ValueError(f"The frozen request differs: {key}.")
        packets[key] = payload.decode("utf-8")
        selected.append(spec)
        requests.append({**case, "mode": "explain", "turns": [{"query": suffix, "level": 3}],
                         "initial_history": [{"role": "user", "content": packets[key]},
                                             {"role": "assistant", "content": "已收到资料包。"}]})
    return packets, requests, selected


def packet_match_report(requests, packets, specs, teaching_sha):
    from src.rag.teaching import _packet_exam_matches, packet_entries, requested_packet_entries

    rows = []
    for request in requests:
        key = request["id"]
        entries = packet_entries([packets[key]])
        anchors = specs[key]["anchors"]
        matches = list(_packet_exam_matches(request["problem"], entries))
        if len(matches) != len(anchors):
            raise ValueError(f"Reference count differs: {key}.")
        parts = [{"expected_locator": anchor["locator"], "expected_document": anchor["id"],
                  "candidates": sorted(entry.locator for entry in candidates),
                  "correct": len(candidates) == 1 and any(
                      (entry.locator, entry.doc_id) == (anchor["locator"], anchor["id"]) for entry in candidates)}
                 for candidates, anchor in zip(matches, anchors, strict=True)]
        resolved = requested_packet_entries(request["problem"], entries)
        rows.append({"id": key, "parts": parts, "resolved_in_order": [entry.locator for entry in resolved],
                     "complete": [entry.locator for entry in resolved] == [a["locator"] for a in anchors]})
    return {"teaching_sha256": teaching_sha, "matched": sum(p["correct"] for row in rows for p in row["parts"]),
            "total": sum(len(row["parts"]) for row in rows), "items": rows}


def new_ratio_requests(base, additions, examples):
    case_file = SEQUENCE_RATIOS / "cases.json"
    cases = read_json(case_file)["cases"]
    histories, earlier_ids = earlier_cases(SEQUENCE_RATIOS)
    histories.extend({"id": row["id"], "source": "knowledge/example", "type": "question", "question": row["stem"]}
                     for row in examples)
    overlap = nearest_matches([{"id": case["id"], "stem": case["problem"]} for case in cases],
                              base + additions + histories)
    used = {case["source"] for case in cases}
    if len(used) != len(cases) or used & earlier_ids or not all(row["accepted"] for row in overlap):
        raise ValueError("The new ratio questions or target evidence overlap a previous evaluation.")
    evidence = []
    for case in cases:
        doc = base[int(case["source"].removeprefix("doc-"))]
        evidence.append({"id": case["source"], "source": doc["source"], "qno": doc["qno"],
                         "text_sha256": digest(doc["text"].encode())})
    write_json(SEQUENCE_RATIOS / "overlap.json", {"cases_sha256": digest(case_file.read_bytes()),
                                                "items": overlap, "evidence": evidence})
    return [{**case, "category": "fresh_sequence_ratio", "mode": "explain", "turns": [{"query": "", "level": 3}]}
            for case in cases]


def run(mode, repeat_case=None):
    prior = read_json(BASE / "responses.json")
    suite = read_json(BASE / "cases.json")
    suffix = suite["instructions"]["long"]
    old_settings = prior["settings"]
    raw, base = load_corpus()
    additions, refs, examples = load_knowledge(len(base))
    corpus_sha = digest(raw)
    if corpus_sha != old_settings["index_sha256"]["v1"]:
        raise ValueError("The frozen corpus differs.")
    if mode == "prepare-fresh":
        prepare_fresh(raw, base, additions, examples)
        return

    packets, requests, selected = {}, [], []
    sources = []
    if mode != "fresh":
        sources.append((BASE, [case for case in suite["cases"] if case["id"] == ORIGINAL],
                        read_json(BASE / "packet_manifest.json"), prior))
    if mode != "original":
        case_file = FRESH / "cases.json"
        manifest = read_json(FRESH / "packet_manifest.json")
        if (manifest["cases_sha256"], manifest["corpus_sha256"]) != (digest(case_file.read_bytes()), corpus_sha):
            raise ValueError("The frozen held-out cases or corpus differ.")
        previous_fresh = FRESH / "responses.json"
        sources.append((FRESH, read_json(case_file)["cases"], manifest,
                        read_json(previous_fresh) if mode != "fresh" else None))
    for packet_dir, cases, manifest, baseline in sources:
        texts, turns, specs_for_group = frozen_requests(packet_dir, cases, manifest, suffix, baseline)
        packets.update(texts)
        requests.extend(turns)
        selected.extend(specs_for_group)
    specs = {item["id"]: item for item in selected}

    sys.path.insert(0, str(ROOT))
    baseline_path = (PACKET_MATCHING / "responses.json" if mode == "sequence-live"
                     else EVAL / "radical_equivalence" / "responses.json")
    last = read_json(baseline_path)["settings"]["source_sha256"]
    source = {name: digest((ROOT / name).read_bytes()) for name in last}
    changes = {name for name in source if source[name] != last[name]}
    expected = {"src/rag/teaching.py"} if mode in {"packet-check", "packet-live", "sequence-live"} else set()
    if changes != expected:
        raise ValueError(f"Expected product changes {expected}, found {changes}.")
    if mode.startswith("packet-"):
        matching = packet_match_report(requests, packets, specs, source["src/rag/teaching.py"])
        if mode != "packet-before" and (matching["matched"] != matching["total"]
                                        or not all(row["complete"] for row in matching["items"])):
            raise ValueError(f"Some packet titles failed to match: {matching}.")
        if mode != "packet-live":
            filename = "before.json" if mode == "packet-before" else "after.json"
            write_json(PACKET_MATCHING / filename, matching)
            print(f"Packet-only matches: {matching['matched']}/{matching['total']}.", flush=True)
            return
        if read_json(PACKET_MATCHING / "after.json") != matching:
            raise ValueError("Run and verify the standalone packet checks before live testing.")
    output = {"original": OUT, "fresh": FRESH, "packet-live": PACKET_MATCHING, "sequence-live": SEQUENCE_RATIOS}[mode]
    if mode == "sequence-live":
        by_id = {request["id"]: request for request in requests}
        requests = [*new_ratio_requests(base, additions, examples), by_id.pop("NLC-02"), *by_id.values()]
    if repeat_case:
        if mode != "packet-live" or repeat_case not in packets:
            raise ValueError("Repeat a known packet case in packet-live mode.")
        output = output / "repeat" / repeat_case
        requests = [request for request in requests if request["id"] == repeat_case]
        selected = [specs[repeat_case]]
        packets = {repeat_case: packets[repeat_case]}

    endpoint = "http://127.0.0.1:8124/v1"
    with urlopen(Request(endpoint + "/models", headers={"Authorization": "Bearer local-eval"}), timeout=15) as response:
        if [model["id"] for model in json.load(response)["data"]] != [ALIAS]:
            raise ValueError("The pinned Qwen alias is unavailable.")
    os.environ.update(DEEPSEEK_BASE_URL=endpoint, DEEPSEEK_MODEL=ALIAS, DEEPSEEK_API_KEY="local-eval",
                      GENERATION_TIMEOUT="900")
    from config import CHROMA_DIR, EMBEDDING_PRECISION, TOP_K

    setup = read_json(BASE / "backend.json")
    expected_index = {"corpus_sha256": old_settings["index_sha256"]["current"],
                      "embedding_precision": old_settings["embedding_precision"]}
    knowledge = read_json(EVAL / "teaching_knowledge" / "knowledge_manifest.json")
    if (setup["model_sha256"] != MODEL_SHA256 or ALIAS != old_settings["model_requested"]
            or CHROMA_DIR.name != SUPPLEMENTED_INDEX or refs != knowledge["added"]
            or read_json(CHROMA_DIR / "evaluation_manifest.json") != expected_index
            or (EMBEDDING_PRECISION, TOP_K) != (old_settings["embedding_precision"], old_settings["v1_global_top_k"])):
        raise ValueError("Use the original Qwen settings and frozen retrieval index.")
    audit = message_auditor([request for request in requests if request["id"] in packets], packets,
                            {"packets": selected})

    def inspect(messages):
        report = inspect_messages(messages)
        if measured := audit(messages):
            report["long_packet"] = measured
        return report

    settings = {"backend": setup, "model_requested": ALIAS, "temperature": old_settings["temperature"],
                "source_sha256": source, "index_sha256": old_settings["index_sha256"],
                "embedding_precision": EMBEDDING_PRECISION, "sympy": False, "query_suffix": suffix,
                "packet_sha256": {key: specs[key]["sha256"] for key in packets}}
    compare(requests, base, additions, settings, CHROMA_DIR, output, inspect_messages=inspect,
            allow_response_errors=True, arms=("current",), record_completion_text=True)
    responses = read_json(output / "responses.json")
    measurements = []
    for key in packets:
        reply, = responses["items"][key]["arms"]["current"]
        calls = []
        for completion in reply["completions"]:
            trace = completion["input_audit"]["long_packet"]
            tokens = completion["prompt_tokens"]
            if (tokens <= THRESHOLD or trace["packet_sha256"] != specs[key]["sha256"] or trace["packet_occurrences"] != 1
                    or any(anchor["char_offset"] is None for anchor in trace["anchors"])):
                raise ValueError(f"The model input was not a complete long packet: {key}.")
            calls.append({"tokens": tokens, "finish_reason": completion["finish_reason"], **trace})
        if not calls:
            raise ValueError(f"No completion usage available for {key}.")
        measurements.append({"id": key, "status": reply["status"], "calls": calls})
    write_json(output / "input_metrics.json", {"threshold": THRESHOLD, "items": measurements})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("original", "prepare-fresh", "fresh", "packet-before", "packet-check",
                                         "packet-live", "sequence-live"), nargs="?", default="original")
    parser.add_argument("--repeat-case", help="Save a separate same-input repeat of one packet-live case.")
    args = parser.parse_args()
    if args.repeat_case and args.mode != "packet-live":
        parser.error("--repeat-case requires packet-live mode")
    run(args.mode, args.repeat_case)
