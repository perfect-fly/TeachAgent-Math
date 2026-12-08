"""Replay the frozen open Qwen benchmark on the current teaching build."""

import argparse
import json
import os
import sys
from urllib.request import Request, urlopen

from eval_acceptance import compare
from eval_open_backend import ALIAS, CASES, EVAL, MODEL_SHA256, OUT as BASE, make_inspector, make_requests, score
from eval_teaching_knowledge import ORIGINAL_INDEX, SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, write_json

OUT = EVAL / "open_backend_final"
BASELINE = BASE / "responses.json"
PACKET_MANIFEST = BASE / "packet_manifest.json"


def frozen_inputs():
    saved = read_json(BASELINE)
    settings = saved["settings"]
    if (digest(CASES.read_bytes()) != settings["cases_sha256"]
            or digest(PACKET_MANIFEST.read_bytes()) != settings["packet_manifest_sha256"]):
        raise ValueError("The original suite or packet manifest differs.")
    suite = read_json(CASES)
    manifest = read_json(PACKET_MANIFEST)
    packets = {}
    for spec in manifest["packets"]:
        contents = (BASE / spec["file"]).read_bytes()
        if digest(contents) != spec["sha256"]:
            raise ValueError(f"The archived packet differs: {spec['id']}.")
        packets[spec["id"]] = contents.decode("utf-8")
    requests = make_requests(suite, packets)
    if len(requests) != 18 or sum(len(case["turns"]) for case in requests) != 20:
        raise ValueError("Expected all 18 original cases and their 20 turns.")
    for case in requests:
        key = case["id"]
        expected = ["\n\n".join(filter(None, (case["problem"] if i == 0 else "", turn["query"])))
                    for i, turn in enumerate(case["turns"])]
        for arm, rows in saved["items"][key]["arms"].items():
            if expected != [row["query"] for row in rows]:
                raise ValueError(f"The archived requests differ: {key}/{arm}.")
    return suite, settings, manifest, packets, requests


def load_frozen_corpus(old):
    raw, base = load_corpus()
    additions, references, examples = load_knowledge(len(base))
    knowledge = read_json(EVAL / "teaching_knowledge" / "knowledge_manifest.json")
    indexes = {"v1": digest(raw), "current": knowledge["corpus_sha256"]}
    if (indexes != old["index_sha256"] or indexes["v1"] != knowledge["base_corpus_sha256"]
            or references != knowledge["added"]):
        raise ValueError("The frozen original or supplemented corpus differs.")
    return base, additions, examples, indexes


def configured_index(port, old, indexes):
    endpoint = f"http://127.0.0.1:{port}/v1"
    os.environ.update(DEEPSEEK_BASE_URL=endpoint, DEEPSEEK_MODEL=ALIAS, DEEPSEEK_API_KEY="local-eval",
                      GENERATION_TIMEOUT=str(old["generation_timeout_seconds"]))
    with urlopen(Request(endpoint + "/models", headers={"Authorization": "Bearer local-eval"}), timeout=15) as reply:
        if [model["id"] for model in json.load(reply)["data"]] != [ALIAS]:
            raise ValueError("The local Qwen alias differs.")
    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, EMBEDDING_PRECISION, GENERATION_TIMEOUT, TOP_K

    if (CHROMA_DIR.name != SUPPLEMENTED_INDEX or EMBEDDING_PRECISION != old["embedding_precision"]
            or TOP_K != old["v1_global_top_k"] or GENERATION_TIMEOUT != old["generation_timeout_seconds"]
            or old["backend"]["model_sha256"] != MODEL_SHA256 or old["model_requested"] != ALIAS):
        raise ValueError("Use the original Qwen and retrieval settings.")
    for arm, path in (("v1", CHROMA_DIR.with_name(ORIGINAL_INDEX)), ("current", CHROMA_DIR)):
        if read_json(path / "evaluation_manifest.json") != {
                "corpus_sha256": indexes[arm], "embedding_precision": EMBEDDING_PRECISION}:
            raise ValueError(f"The {arm} index manifest differs.")
    return CHROMA_DIR


def run(port):
    _, old, manifest, packets, requests = frozen_inputs()
    base, additions, _, indexes = load_frozen_corpus(old)
    pinned_sources = read_json(EVAL / "vector_rendering" / "replay.json")["source_sha256"]
    sources = {name: digest((ROOT / name).read_bytes()) for name in pinned_sources}
    if sources != pinned_sources:
        raise ValueError("The current product source differs from the last verified build.")
    expected_sources = {"src/rag/retriever.py", "src/rag/generator.py", "src/rag/teaching.py",
                        "src/rag/exam_lookup.py", "src/rag/radical_equivalence.py"}
    if {name for name in sources if sources[name] != old["source_sha256"].get(name)} != expected_sources:
        raise ValueError("Unexpected product differences from the archived comparison.")
    index = configured_index(port, old, indexes)

    settings = {**old, "source_sha256": sources, "baseline_responses_sha256": digest(BASELINE.read_bytes()),
                "baseline_metric_sha256": digest((BASE / "metrics.json").read_bytes())}
    compare(requests, base, additions, settings, index, OUT,
            inspect_messages=make_inspector(requests, packets, manifest),
            allow_response_errors=True, arms=("current",), record_completion_text=True)


def grade():
    suite, _, _, _, _ = frozen_inputs()
    score(suite, output_dir=OUT, arms=("current",))
    archived = read_json(BASE / "metrics.json")
    latest = read_json(OUT / "metrics.json")
    settings = read_json(OUT / "responses.json")["settings"]
    if (archived["responses_sha256"] != digest(BASELINE.read_bytes())
            or settings["baseline_metric_sha256"] != digest((BASE / "metrics.json").read_bytes())):
        raise ValueError("The archived comparison no longer matches the run manifest.")
    comparison = {"v1": archived["arms"]["v1"], "v2_before": archived["arms"]["current"],
                  "v2_current": latest["arms"]["current"]}
    write_json(OUT / "comparison.json", {"cases": 18, "turns_per_version": 20, "comparison": comparison})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "score"))
    parser.add_argument("--port", default=8124, type=int)
    args = parser.parse_args()
    if args.action == "run":
        run(args.port)
    else:
        grade()
