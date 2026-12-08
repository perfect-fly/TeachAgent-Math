"""Pass three frozen packs of public exam material through both teaching endpoints."""

import argparse
import json
import sys

from eval_acceptance import ARMS, compare
from eval_teaching_knowledge import ORIGINAL_INDEX, SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, nearest_matches, normalize, write_json


EVAL = ROOT / "data" / "eval"
OUT = EVAL / "long_context_real"
CASES = OUT / "cases.json"
PACKETS = OUT / "packets"
ACCEPTANCE = EVAL / "v2_final" / "paired_acceptance" / "responses.json"
LOCAL_TOKENIZER = ROOT / "models" / "bge-m3" / "tokenizer.json"
THRESHOLD = 32_768
PACKET_TARGET = 48_000
PLACEMENTS = (("front", .07), ("middle", .50), ("end", .92))
SOURCE_URL = "https://github.com/LightYourJourney/gaokao-math-latex"
HELD_OUT = {"doc-010142", "doc-009674"}  # XD-05 remains a separate regression.


def freeze(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Frozen file differs from regenerated content: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def packet_for(case, base, excluded_shapes, tokenizer, *, target_tokens=PACKET_TARGET):
    pack_id = case["id"]
    header = (
        f"【公开真题资料包 {pack_id}】{case['title']}\n"
        f"来源 {SOURCE_URL} · CC BY 4.0\n"
        "以下是归档真题原文及讲解，条目编号供后续答题时核查出处。\n\n"
    )
    candidates = sorted(
        (i for i, row in enumerate(base)
         if row["type"] == "question" and str(row["year"]).isdigit() and int(row["year"]) >= 2000
         and any(word in row["question"] for word in case["keywords"])),
        key=lambda i: digest(f"{pack_id}:{i}".encode()),
    )
    blocks, documents, anchors = [header], [], []
    used_shapes = set(excluded_shapes)
    offset = len(header)

    def count(contents):
        return len(tokenizer.encode(contents, add_special_tokens=False).ids)

    tokens = count(header)

    def append(index):
        nonlocal offset, tokens
        row = base[index]
        doc_id = f"doc-{index:06d}"
        locator = f"{pack_id}-{len(documents) + 1:03d}"
        label = f"【条目 {locator}｜{doc_id}｜{row['year']} {row['exam']} 第{row['qno']}题｜{row['source']}】\n"
        block = f"{label}{row['text'].strip()}\n\n"
        info = {
            "id": doc_id, "locator": locator, "source": row["source"],
            "year": row["year"], "exam": row["exam"], "qno": row["qno"],
            "packet_char_offset": offset, "packet_bge_token_offset_approx": tokens,
            "text_sha256": digest(row["text"].encode()),
        }
        documents.append(info)
        blocks.append(block)
        offset += len(block)
        tokens += count(block)
        return info

    remaining = iter(candidates)

    def fill_to(target):
        for index in remaining:
            shape = normalize(base[index]["question"])[1]
            if shape and shape not in used_shapes:
                used_shapes.add(shape)
                append(index)
            if tokens >= target:
                return
        raise ValueError(f"Insufficient distinct public material for {pack_id}.")

    for (position, fraction), spec in zip(PLACEMENTS, case["anchors"], strict=True):
        fill_to(target_tokens * fraction)
        info = append(int(spec["id"].removeprefix("doc-")))
        anchors.append({**info, "position": position, "fingerprint": spec["fingerprint"]})

    fill_to(target_tokens)
    packet = "".join(blocks).rstrip()
    for anchor, (_, expected) in zip(anchors, PLACEMENTS, strict=True):
        anchor["packet_bge_fraction_approx"] = round(anchor["packet_bge_token_offset_approx"] / tokens, 4)
        if abs(anchor["packet_bge_fraction_approx"] - expected) > .035:
            raise ValueError(f"Evidence is not at its intended position: {anchor['id']}.")
    return packet, {
        "id": pack_id, "file": f"packets/{pack_id}.txt", "sha256": digest(packet.encode()),
        "chars": len(packet), "packet_bge_tokens_approx": tokens,
        "document_count": len(documents), "source_file_count": len({d["source"] for d in documents}),
        "anchors": anchors, "documents": documents,
    }


def prepare(suite, raw, base):
    from tokenizers import Tokenizer

    cases = suite["cases"]
    if len(cases) != 3 or len({c["id"] for c in cases}) != 3:
        raise ValueError("Expected exactly three distinct cases.")
    gold_ids = [s["id"] for case in cases for s in case["anchors"]]
    if len(set(gold_ids)) != 9 or HELD_OUT.intersection(gold_ids):
        raise ValueError("Expected nine distinct evidence IDs outside the held-out regression.")
    for case in cases:
        source_files = set()
        for spec in case["anchors"]:
            row = base[int(spec["id"].removeprefix("doc-"))]
            if row["type"] != "question" or spec["fingerprint"] not in row["text"]:
                raise ValueError(f"Invalid source or fingerprint: {spec['id']}.")
            source_files.add(row["source"])
        if len(source_files) != 3:
            raise ValueError("Each target fact must come from a distinct exam file.")

    previous_suite = read_json(EVAL / "cross_document" / "cases.json")["cases"]
    earlier_questions = [
        {"id": c["id"], "source": "cross_document/cases.json", "question": c["problem"], "type": "question"}
        for c in previous_suite
    ]
    overlap = nearest_matches([{"id": c["id"], "stem": c["problem"]} for c in cases], base + earlier_questions)
    if any(not row["accepted"] for row in overlap):
        raise ValueError("A long-context question duplicates an exam or cross-document problem.")

    tokenizer = Tokenizer.from_file(str(LOCAL_TOKENIZER))
    tokenizer.no_truncation()
    excluded_shapes = {
        normalize(base[int(doc_id.removeprefix("doc-"))]["question"])[1]
        for doc_id in set(gold_ids) | HELD_OUT
    }
    manifest = {
        "suite": suite["id"], "cases_sha256": digest(CASES.read_bytes()), "base_corpus_sha256": digest(raw),
        "local_tokenizer_sha256": digest(LOCAL_TOKENIZER.read_bytes()), "provider_prompt_threshold": THRESHOLD,
        "packet_target_bge_tokens_approx": PACKET_TARGET, "upstream": SOURCE_URL,
        "overlap": overlap, "packets": [],
    }
    packets = {}
    for case in cases:
        packet, spec = packet_for(case, base, excluded_shapes, tokenizer)
        packets[case["id"]] = packet
        manifest["packets"].append(spec)
        freeze(OUT / spec["file"], packet.encode())
        print(f"{case['id']}: {spec['document_count']} records, ~{spec['packet_bge_tokens_approx']} BGE tokens", flush=True)

    payload = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
    freeze(OUT / "packet_manifest.json", payload)
    return packets, manifest, digest(payload)


def message_auditor(requests, packets, manifest):
    specs = {item["id"]: item for item in manifest["packets"]}
    queries = {case["id"]: case["problem"] for case in requests}

    def audit(messages):
        combined = "\n".join(m["content"] for m in messages)
        case_id = next((case_id for case_id, query in queries.items() if query in combined), None)
        if case_id is None:
            return None  # Warm-up request.
        packet = packets[case_id]
        start = combined.find(packet)
        outside = combined if start < 0 else combined[:start] + combined[start + len(packet):]
        positions = []
        for anchor in specs[case_id]["anchors"]:
            offset = combined.find(f"【条目 {anchor['locator']}｜")
            positions.append({
                "position": anchor["position"], "id": anchor["id"], "locator": anchor["locator"],
                "char_offset": offset if offset != -1 else None,
                "char_fraction": round(offset / len(combined), 4) if offset != -1 else None,
                "fingerprint_outside_packet": anchor["fingerprint"] in outside,
            })
        return {
            "case_id": case_id, "packet_occurrences": combined.count(packet),
            "packet_sha256": digest(combined[start:start + len(packet)].encode()) if start != -1 else None,
            "packet_start_char": start if start != -1 else None,
            "messages": [{"role": m["role"], "chars": len(m["content"])} for m in messages],
            "message_chars_including_separator": len(combined),
            "anchors": positions,
        }

    return audit


def input_metrics(manifest, state):
    rows = []
    for packet in manifest["packets"]:
        for arm in ARMS:
            response, = state["items"][packet["id"]]["arms"][arm]
            target_ids = {a["id"] for a in packet["anchors"]}
            calls = []
            for completion in response["completions"]:
                audit = completion.get("input_audit") or {}
                num_tokens = completion.get("prompt_tokens")
                calls.append({
                    "prompt_tokens": num_tokens, "completion_tokens": completion.get("completion_tokens"),
                    "over_32768": num_tokens > THRESHOLD if num_tokens is not None else None,
                    "complete_packet": audit.get("packet_occurrences") == 1 and audit.get("packet_sha256") == packet["sha256"],
                    "anchors": audit.get("anchors", []),
                })
            rows.append({
                "id": packet["id"], "arm": arm, "status": response["status"],
                "elapsed_ms": response["elapsed_ms"], "calls": calls,
                "also_retrieved": [c["id"] for c in response["retrieved"] if c["id"] in target_ids],
            })
    return {"threshold": THRESHOLD, "rows": rows}


def main(prepare_only):
    suite = read_json(CASES)
    raw, base = load_corpus()
    packets, manifest, manifest_sha = prepare(suite, raw, base)
    if prepare_only:
        return
    additions, refs, _ = load_knowledge(len(base))
    knowledge = read_json(EVAL / "teaching_knowledge" / "knowledge_manifest.json")
    if digest(raw) != knowledge["base_corpus_sha256"] or refs != knowledge["added"]:
        raise ValueError("The existing corpus differs from the knowledge manifest.")

    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, DEEPSEEK_API_KEY, DEEPSEEK_MODEL, EMBEDDING_PRECISION, TOP_K

    previous = read_json(ACCEPTANCE)["settings"]
    index_hashes = {"v1": knowledge["base_corpus_sha256"], "current": knowledge["corpus_sha256"]}
    if not DEEPSEEK_API_KEY or CHROMA_DIR.name != SUPPLEMENTED_INDEX or index_hashes != previous["index_sha256"]:
        raise ValueError("Use the paired acceptance's existing indexes and model credentials.")
    if (DEEPSEEK_MODEL, EMBEDDING_PRECISION, TOP_K) != (
        previous["model_requested"], previous["embedding_precision"], previous["v1_global_top_k"],
    ):
        raise ValueError("Model, embedding precision, or v1 top-k differs from paired acceptance.")
    for arm, index in (("v1", CHROMA_DIR.with_name(ORIGINAL_INDEX)), ("current", CHROMA_DIR)):
        expected = {"corpus_sha256": index_hashes[arm], "embedding_precision": EMBEDDING_PRECISION}
        if read_json(index / "evaluation_manifest.json") != expected:
            raise ValueError(f"The existing {arm} index does not match its manifest.")
    sources = {name: digest((ROOT / name).read_bytes()) for name in previous["source_sha256"]}
    if sources != previous["source_sha256"]:
        raise ValueError("Production code differs from the verified v2.0 acceptance.")

    settings = {
        "cases_sha256": manifest["cases_sha256"], "packet_manifest_sha256": manifest_sha,
        "index_sha256": index_hashes, "source_sha256": sources, "model_requested": DEEPSEEK_MODEL,
        "temperature": previous["temperature"], "embedding_precision": EMBEDDING_PRECISION,
        "v1_global_top_k": TOP_K, "sympy": False, "serial": True, "prompt_token_threshold": THRESHOLD,
    }
    requests = [
        {
            "id": c["id"], "problem": c["problem"], "turns": [{"query": suite["instructions"], "level": 3}],
            "mode": "explain", "category": "long_context",
            "initial_history": [
                {"role": "user", "content": packets[c["id"]]},
                {"role": "assistant", "content": "已收到资料包。后续将按资料包的出处核查。"},
            ],
        }
        for c in suite["cases"]
    ]
    inspect_messages = message_auditor(requests, packets, manifest)
    compare(requests, base, additions, settings, CHROMA_DIR, OUT, inspect_messages=inspect_messages)
    state = read_json(OUT / "responses.json")
    write_json(OUT / "input_metrics.json", input_metrics(manifest, state))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    main(parser.parse_args().prepare_only)
