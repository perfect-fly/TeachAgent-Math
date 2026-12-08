"""Replay the four open-model cross-document questions with their two gold documents."""

import argparse
import json
import os
import sys
from contextlib import asynccontextmanager
from urllib.request import Request, urlopen
from unittest.mock import patch

from independent_eval_data import ROOT, digest, load_corpus, write_json

BASE = ROOT / "data" / "eval" / "open_backend"
OUT = BASE.with_name("oracle_evidence")
ARMS = ("v1", "current")
STEPS = ("A", "B")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs():
    cases_file, previous_file = (BASE / name for name in ("cases.json", "responses.json"))
    previous = read(previous_file)
    settings = previous["settings"]
    baseline = read(BASE / "metrics.json")
    if (digest(cases_file.read_bytes()) != settings["cases_sha256"]
            or digest(previous_file.read_bytes()) != baseline["responses_sha256"]):
        raise ValueError("The frozen baseline changed.")
    raw, corpus = load_corpus()
    if digest(raw) != settings["index_sha256"]["v1"]:
        raise ValueError("The original corpus snapshot changed.")
    suite = read(cases_file)
    suffix = suite["instructions"]["cross_document"]
    audited = read(BASE / "audit.json")["sources"]
    cases = []
    for case in suite["cases"]:
        if case["category"] != "cross_document":
            continue
        key = case["id"]
        query = "\n\n".join((case["problem"], suffix))
        chunks = []
        for step in STEPS:
            doc_id = case["sources"][step]
            row = corpus[int(doc_id.removeprefix("doc-"))]
            expected = next(source for source in audited[key] if source["id"] == doc_id)
            if digest(row["text"].encode()) != expected["text_sha256"]:
                raise ValueError(f"The archived evidence changed: {doc_id}.")
            chunks.append({**row, "id": doc_id})
        for arm in ARMS:
            old, = previous["items"][key]["arms"][arm]
            if old["query"] != query or old["level_requested"] != 3:
                raise ValueError(f"Question differs from the previous run: {key}.")
            if any(c["model"] != settings["model_requested"] for c in old["completions"]):
                raise ValueError(f"Model differs in the saved baseline: {key} {arm}.")
            if {chunk["id"] for chunk in chunks} & {d["id"] for d in old["retrieved"]}:
                raise ValueError(f"The baseline already had a target document: {key} {arm}.")
        cases.append({"id": key, "query": query, "chunks": chunks})
    if len(cases) != 4:
        raise ValueError("Expected exactly four previously frozen cross-document cases.")
    return cases, {"baseline_sha256": baseline["responses_sha256"], "cases_sha256": settings["cases_sha256"],
                   "model": settings["model_requested"], "temperature": settings["temperature"],
                   "source_sha256": settings["source_sha256"], "backend": settings["backend"],
                   "sympy": False, "context_policy": "Full A and B corpus documents in requested order only"}


class FixedEvidence:
    def __init__(self, cases):
        self.by_query = {case["query"]: case["chunks"] for case in cases}

    def search(self, query, *, strategy="v1"):
        return self.by_query[query]


@asynccontextmanager
async def no_startup(_app):
    yield


def live(cases, settings):
    endpoint = "http://127.0.0.1:8124"
    headers = {"Authorization": "Bearer local-eval"}
    with urlopen(Request(endpoint + "/v1/models", headers=headers), timeout=15) as response:
        if [model["id"] for model in json.load(response)["data"]] != [settings["model"]]:
            raise ValueError("The local endpoint did not advertise the previous Qwen model.")
    with urlopen(Request(endpoint + "/props", headers=headers), timeout=15) as response:
        props = json.load(response)
    if props["default_generation_settings"]["n_ctx"] != settings["backend"]["context"]:
        raise ValueError("The local endpoint has a different context limit.")
    os.environ.update(DEEPSEEK_BASE_URL=endpoint + "/v1", DEEPSEEK_MODEL=settings["model"],
                      DEEPSEEK_API_KEY="local-eval", GENERATION_TIMEOUT="900")
    sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient
    from src.api import main as api
    from src.rag.generator import Generator
    from src.rag.prompts import build_context, build_user_prompt

    if any(digest((ROOT / name).read_bytes()) != sha for name, sha in settings["source_sha256"].items()):
        raise ValueError("Production files differ from the previous run.")

    path = OUT / "responses.json"
    saved = read(path) if path.exists() else {"settings": settings, "items": {}}
    if saved["settings"] != settings:
        raise ValueError("Saved responses belong to a different comparison.")
    generator = Generator(FixedEvidence(cases))
    completion = generator.client.chat.completions
    create = completion.create
    with patch.object(api, "generator", generator), patch.object(api.app.router, "lifespan_context", no_startup):
        with TestClient(api.app) as client:
            for index, case in enumerate(cases):
                key, query, chunks = (case[field] for field in ("id", "query", "chunks"))
                arms = saved["items"].setdefault(key, {})
                for arm in (ARMS if index % 2 == 0 else ARMS[::-1]):
                    if arm in arms:
                        continue
                    v2 = arm == "current"
                    context = build_context(chunks, evidence_ids=v2)
                    user_prompt = build_user_prompt(query, context)
                    calls = []

                    def record(**kwargs):
                        messages = kwargs["messages"]
                        if (messages[-1]["content"] != user_prompt or kwargs["model"] != settings["model"]
                                or kwargs["temperature"] != settings["temperature"]):
                            raise ValueError("Unexpected model settings or content in the diagnostic.")
                        result = create(**kwargs)
                        choice = result.choices[0]
                        calls.append({"model": result.model, "system": messages[0]["content"],
                                      "user_prompt_sha256": digest(user_prompt.encode()),
                                      "prompt_tokens": result.usage.prompt_tokens,
                                      "completion_tokens": result.usage.completion_tokens,
                                      "finish_reason": choice.finish_reason, "raw_answer": choice.message.content})
                        return result

                    body = {"query": query, "level": 3, "history": []}
                    if v2:
                        body.update(retrieval="hybrid", teaching="stepwise")
                    with patch.object(completion, "create", side_effect=record):
                        response = client.post("/api/chat", json=body)
                    if not calls or any(call["model"] != settings["model"] for call in calls):
                        raise RuntimeError(f"No usable model trace for {key} {arm}.")
                    payload = response.json()
                    answer = payload.get("answer", "")
                    visible = response.is_success and bool(answer) and not answer.startswith("生成失败：")
                    arms[arm] = {"query": query, "status": "ok" if visible else "error",
                                 "injected_evidence": [chunk["id"] for chunk in chunks],
                                 "reference_context": context, "completions": calls, "response": payload}
                    write_json(path, saved)
                    print(f"{key} {arm}: {arms[arm]['status']} ({len(calls)} model call(s))", flush=True)


def score(cases, settings):
    path = OUT / "responses.json"
    responses = read(path)
    review = read(OUT / "review.json")
    if review["responses_sha256"] != digest(path.read_bytes()) or responses["settings"] != settings:
        raise ValueError("The response file does not match the reviewed diagnostic.")
    marks = {(row["id"], row["arm"]): row for row in review["items"]}
    expected = {(case["id"], arm) for case in cases for arm in ARMS}
    if len(marks) != len(review["items"]) or marks.keys() != expected:
        raise ValueError("One review per arm and question is required.")
    previous = read(BASE / "metrics.json")
    baseline = {}
    totals = {}
    for arm in ARMS:
        rows = [marks[case["id"], arm] for case in cases]
        arm_response = [responses["items"][case["id"]][arm] for case in cases]
        old_group = previous["arms"][arm]["groups"]["cross_document"]
        baseline[arm] = {"target_documents": old_group["evidence_total"],
                         "target_documents_visible": old_group["evidence_found"],
                         "correct_step_citations": sum(row["tp"] for row in previous["rows"]
                                                       if row["arm"] == arm and row["category"] == "cross_document"),
                         "final_answers_correct": old_group["math_correct"]}
        totals[arm] = {
            "target_documents": len(cases) * 2,
            "target_documents_visible": sum(len(row["injected_evidence"]) for row in arm_response),
            "conditions_correct": sum(row["steps"][step]["conditions_correct"] for row in rows for step in STEPS),
            "subresults_correct": sum(row["steps"][step]["value_correct"] for row in rows for step in STEPS),
            "correct_step_citations": sum(row["steps"][step]["citation_correct"] for row in rows for step in STEPS),
            "both_step_citations_correct": sum(all(row["steps"][step]["citation_correct"] for step in STEPS) for row in rows),
            "final_answers_correct": sum(row["final_correct"] for row in rows),
            "both_subresults_correct": sum(all(row["steps"][step]["value_correct"] for step in STEPS) for row in rows),
            "displayed": sum(row["status"] == "ok" for row in arm_response),
            "at_output_limit": sum(row["completions"][-1]["finish_reason"] == "length" for row in arm_response),
        }
    write_json(OUT / "metrics.json", {"responses_sha256": review["responses_sha256"],
                                    "baseline_sha256": settings["baseline_sha256"],
                                    "retrieved_baseline": baseline, "given_both_documents": totals})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "score"))
    args = parser.parse_args()
    cases, settings = inputs()
    if args.action == "run":
        live(cases, settings)
    elif args.action == "score":
        score(cases, settings)
    else:
        print(f"Verified {len(cases)} original questions and {sum(len(case['chunks']) for case in cases)} full source documents.")


if __name__ == "__main__":
    main()
