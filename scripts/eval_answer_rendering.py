"""Replay original failed turns against the page's API and trace output validation."""

import argparse
import json
import sys
from time import perf_counter
from traceback import extract_tb
from unittest.mock import patch

from eval_ablation import verify_index
from eval_acceptance import RESULTS as ACCEPTANCE_RESULTS
from eval_teaching_knowledge import OUT as KNOWLEDGE_RUN
from eval_teaching_knowledge import SUPPLEMENTED_INDEX, load_knowledge, read_json
from eval_telescoping import RESULTS as TELESCOPING_RESULTS, history_from
from independent_eval_data import ROOT, digest, load_corpus, write_json

OUT = ROOT / "data" / "eval" / "answer_rendering"
TARGETS = {"HARD-03": 4, "REG-02": 2}


def checked_inputs():
    from config import CHROMA_DIR, DEEPSEEK_API_KEY, DEEPSEEK_MODEL, EMBEDDING_PRECISION

    acceptance = read_json(ACCEPTANCE_RESULTS)
    telescoping = read_json(TELESCOPING_RESULTS)
    previous = telescoping["settings"]
    raw, base = load_corpus()
    additions, refs, _ = load_knowledge(len(base))
    knowledge = read_json(KNOWLEDGE_RUN / "knowledge_manifest.json")
    retrieval_sha = {path: digest((ROOT / path).read_bytes()) for path in previous["retrieval_sha256"]}
    if retrieval_sha != previous["retrieval_sha256"] or digest(raw) != knowledge["base_corpus_sha256"] or refs != knowledge["added"]:
        raise ValueError("Retrieval code or knowledge differs from the previous run.")
    index = {"corpus_sha256": previous["corpus_sha256"], "embedding_precision": EMBEDDING_PRECISION}
    if CHROMA_DIR.name != SUPPLEMENTED_INDEX or read_json(CHROMA_DIR / "evaluation_manifest.json") != index:
        raise ValueError("Use the same supplemented index as the previous run.")
    if not DEEPSEEK_API_KEY or (DEEPSEEK_MODEL, EMBEDDING_PRECISION) != (previous["requested_model"], previous["embedding_precision"]):
        raise ValueError("Model or embedding precision differs from the previous run.")

    cases = {}
    for case, turn in TARGETS.items():
        rows = acceptance["items"][case]["arms"]["current"]
        original = rows[turn - 1]
        replay = telescoping["failure_replays"]["REPLAY-" + case]
        history = history_from(rows[:turn - 1])
        if not original["failed_attempts"] or (history, original["query"], original["level_requested"]) != (
            replay["history"], replay["query"], replay["level_requested"],
        ):
            raise ValueError(f"Frozen replay differs from the original conversation: {case}.")
        cases[case] = {
            "turn": turn, "body": {
                "query": original["query"], "history": history, "level": original["level_requested"],
                "retrieval": "hybrid", "teaching": "stepwise",
            },
            "original_evidence_ids": original["retrieved_evidence_ids"],
            "previous_replay_status": replay["status"],
        }
    settings = {
        **index, "retrieval_sha256": retrieval_sha, "requested_model": DEEPSEEK_MODEL, "sympy": False,
        "temperature": previous["temperature"], "test_retries": 0,
        "acceptance_results_sha256": digest(ACCEPTANCE_RESULTS.read_bytes()),
        "code_sha256": {path: digest((ROOT / path).read_bytes()) for path in ("src/rag/generator.py", "src/rag/teaching.py")},
    }
    return base + additions, cases, settings


def run(output, requested_cases, sample_count, *, extra_cases=None):
    sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient

    from src.api import main as api
    from src.rag import generator as generation

    corpus, cases, settings = checked_inputs()
    if extra_cases:
        cases.update(extra_cases)
        for path in ("src/rag/telescoping.py", "src/rag/conversation.py", "src/rag/prompts.py"):
            settings["code_sha256"][path] = digest((ROOT / path).read_bytes())
    state = {"settings": settings, "cases": {}}
    with TestClient(api.app) as client:
        verify_index(api.retriever.col, corpus)
        api.generator.sympy_tool = None
        client.post("/api/search", json={"query": "高中数学公式", "retrieval": "hybrid"}).raise_for_status()
        completions = api.generator.client.chat.completions
        create = completions.create
        parse_steps = generation.parse_steps

        def track_completion(**kwargs):
            response = create(**kwargs)
            choice = response.choices[0]
            trace["completions"].append({
                "model": response.model, "finish_reason": choice.finish_reason,
                "content": choice.message.content,
            })
            return response

        def track_parse(raw, mode, level):
            attempt = trace["completions"][-1]
            try:
                parsed = parse_steps(raw, mode, level)
            except ValueError as error:
                attempt["validation"] = {"status": "rejected", "reason": str(error)}
                if isinstance(error.__cause__, json.JSONDecodeError):
                    cause = error.__cause__
                    attempt["validation"].update(json_error=cause.msg, json_error_offset=cause.pos)
                raise
            attempt["validation"] = {"status": "accepted"}
            return parsed

        def track_warning(message, *args):
            if message == "generation failed: %s":
                error = args[0]
                trace["generation_error"] = {
                    "type": type(error).__name__,
                    "frames": [{"file": ROOT.joinpath(frame.filename).name, "function": frame.name, "line": frame.lineno}
                               for frame in extract_tb(error.__traceback__)],
                }

        with (patch.object(completions, "create", side_effect=track_completion),
              patch.object(generation, "parse_steps", side_effect=track_parse),
              patch.object(generation.logger, "warning", side_effect=track_warning)):
            for case in requested_cases:
                setup = cases[case]
                entries = []
                state["cases"][case] = {**setup, "samples": entries}
                for _ in range(sample_count):
                    trace = {"completions": []}
                    started = perf_counter()
                    response = client.post(setup.get("endpoint", "/api/chat/guided"), json=setup["body"])
                    data = response.json()
                    answer = data.get("answer", "")
                    ok = response.is_success and bool(answer) and not answer.startswith("生成失败：")
                    entries.append({
                        **trace, "http_status": response.status_code, "status": "ok" if ok else "error",
                        "elapsed_ms": round((perf_counter() - started) * 1000, 2),
                        "api": data if ok else {key: data[key] for key in ("steps", "next_question") if key in data},
                    })
                    write_json(output, state)
                    print(f"{case} sample {len(entries)}: {entries[-1]['status']}, "
                          f"{len(trace['completions'])} completions", flush=True)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", choices=("diagnostics", "responses", "hint_wording", "complement_wording"))
    parser.add_argument("--cases", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--samples", type=int, default=1)
    options = parser.parse_args()
    run(OUT / f"{options.output}.json", options.cases, options.samples)
