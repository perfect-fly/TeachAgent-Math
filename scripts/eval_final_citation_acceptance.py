"""Replay the frozen citation set and two held-out regressions on current teaching."""

import argparse
import sys

from eval_acceptance import compare
from eval_cross_document import EVAL
from eval_real_long_context import THRESHOLD, message_auditor
from eval_refusal_hallucination import inspect_messages as inspect_references
from eval_step_citations import CASES as CITATION_CASES, OUT as CITATION_RUN, scores_by_attempt
from eval_teaching_knowledge import SUPPLEMENTED_INDEX, load_knowledge, read_json
from independent_eval_data import ROOT, digest, load_corpus, write_json


OUT = EVAL / "final_citation_acceptance"
SEATING_OUT = EVAL / "sequential_seating"
LATEX_OUT = EVAL / "latex_delimiters"
STABILITY_OUT = EVAL / "lc02_stability"
PLAIN_MATH_OUT = EVAL / "plain_math_stability"
CITATION_RECHECK_OUT = EVAL / "final_citation_recheck"
TRIG_OUT = EVAL / "trig_rendering"
PACKET_OUT = EVAL / "packet_locators"
PACKET_STABILITY_OUT = EVAL / "packet_locator_stability"
PACKET_SOURCE_OUT = EVAL / "packet_source_validation"
ARRANGEMENT_OUT = EVAL / "arrangement_probability"
FINAL_ACCEPTANCE_OUT = EVAL / "final_acceptance"
CITATION_SYNTHESIS_OUT = EVAL / "citation_synthesis"
CT02_GEOMETRY_OUT = EVAL / "ct02_geometry"
RESPONSES = OUT / "responses.json"
REVIEW = OUT / "review.json"
LAST_VERIFIED = EVAL / "ct06_first_response" / "regression" / "responses.json"
XD = EVAL / "cross_document"
LC = EVAL / "long_context_real"
SCORE_ARMS = ("v1", "before", "current")


def single_request(case, suffix, old_rows, category):
    problem = case["problem"]
    query = "\n\n".join((problem, suffix))
    if any(len(rows) != 1 or rows[0]["query"] != query or rows[0]["level_requested"] != 3
           for rows in old_rows.values()):
        raise ValueError(f"The frozen student request differs for {case['id']}.")
    return {
        "id": case["id"], "problem": problem, "category": category, "mode": "explain",
        "turns": [{"query": suffix, "level": 3}],
    }


def requests_for(suite, history):
    requests = [
        single_request(case, suite["prompt_suffix"], history["items"][case["id"]]["arms"], "step_citation")
        for case in suite["cases"]
    ]
    previous_regressions = {}
    for path, case_id, suffix in ((XD, "XD-05", "answer_instructions"), (LC, "LC-02", "instructions")):
        recorded = read_json(path / "responses.json")
        manifest = read_json(path / "cases.json")
        if digest((path / "cases.json").read_bytes()) != recorded["settings"]["cases_sha256"]:
            raise ValueError(f"The frozen benchmark differs for {case_id}.")
        case = next(c for c in manifest["cases"] if c["id"] == case_id)
        previous_regressions[case_id] = recorded["items"][case_id]["arms"]
        requests.append(single_request(case, manifest[suffix], previous_regressions[case_id], "regression"))

    packet_manifest = read_json(LC / "packet_manifest.json")
    spec = next(pack for pack in packet_manifest["packets"] if pack["id"] == "LC-02")
    raw_packet = (LC / spec["file"]).read_bytes()
    old_lc, = previous_regressions["LC-02"]["current"]
    old_input = old_lc["completions"][-1]["input_audit"]
    if digest(raw_packet) != spec["sha256"] or old_input["packet_sha256"] != spec["sha256"]:
        raise ValueError("The previous long-context packet has changed.")
    packet = raw_packet.decode("utf-8")
    long_case = requests[-1]
    long_case["initial_history"] = [
        {"role": "user", "content": packet},
        {"role": "assistant", "content": "已收到资料包。后续将按资料包的出处核查。"},
    ]
    audit_long = message_auditor([long_case], {"LC-02": packet}, {"packets": [spec]})

    def inspect(messages):
        capture = inspect_references(messages)
        if any(message["role"] == "system" and "上次把逐次就座的完整路径当成等概率" in message["content"]
               for message in messages):
            capture["seating_probability_retry"] = True
        if any(message["role"] == "system" and "上次未符合输出格式" in message["content"] for message in messages):
            capture["format_retry"] = True
        if any(message["role"] == "system" and "上次资料包出处核对未通过" in message["content"]
               for message in messages):
            capture["packet_source_retry"] = True
        if any(message["role"] == "system" and "上次指定志愿者安排的概率核对未通过" in message["content"]
               for message in messages):
            capture["arrangement_probability_retry"] = True
        long_input = audit_long(messages)
        if long_input is not None:
            capture["long_packet"] = long_input
        return capture

    return requests, inspect, spec


def live(suite, history, audit_only, *, regression_output=None):
    requests, inspect, packet = requests_for(suite, history)
    stability = regression_output in {STABILITY_OUT, PLAIN_MATH_OUT}
    citation_recheck = regression_output in {CITATION_RECHECK_OUT, CITATION_SYNTHESIS_OUT}
    citation_synthesis = regression_output == CITATION_SYNTHESIS_OUT
    ct02_geometry = regression_output == CT02_GEOMETRY_OUT
    final_acceptance = regression_output == FINAL_ACCEPTANCE_OUT
    trig_recheck = regression_output == TRIG_OUT
    packet_recheck = regression_output == PACKET_OUT
    packet_source_check = regression_output == PACKET_SOURCE_OUT
    arrangement_recheck = regression_output == ARRANGEMENT_OUT
    packet_stability = regression_output in {PACKET_STABILITY_OUT, PACKET_SOURCE_OUT, ARRANGEMENT_OUT}
    if packet_stability:
        by_id = {case["id"]: case for case in requests}
        requests = [{**by_id["LC-02"], "id": f"LC-02-{run}"} for run in range(1, 4)]
        if not arrangement_recheck:
            requests.extend(by_id[key] for key in ("CT-02", "XD-05"))
    elif trig_recheck or packet_recheck:
        by_id = {case["id"]: case for case in requests}
        order = ("LC-02", "CT-02", "XD-05") if packet_recheck else ("CT-02", "LC-02", "XD-05")
        requests = [by_id[key] for key in order]
    elif ct02_geometry:
        ct02 = next(case for case in requests if case["id"] == "CT-02")
        requests = [{**ct02, "id": f"CT-02-{run}"} for run in range(1, 4)]
    elif citation_recheck or final_acceptance:
        requests = [case for case in requests if case["category"] == "step_citation"
                    or (final_acceptance and case["id"] == "XD-05")]
    elif regression_output:
        requests = [case for case in requests if case["id"] in {"XD-05", "LC-02"}]
    if stability:
        xd_case, lc_case = requests
        requests = [{**lc_case, "id": f"LC-02-{run}"} for run in range(1, 4)] + [xd_case]
    if audit_only:
        print(f"Verified {len(requests)} original requests and the LC-02 packet hash.")
        return
    sys.path.insert(0, str(ROOT))
    from config import CHROMA_DIR, DEEPSEEK_API_KEY, DEEPSEEK_MODEL, EMBEDDING_PRECISION, TOP_K

    raw, base = load_corpus()
    additions, refs, _ = load_knowledge(len(base))
    knowledge = read_json(EVAL / "teaching_knowledge" / "knowledge_manifest.json")
    recorded = history["settings"]
    index_hashes = {"v1": knowledge["base_corpus_sha256"], "current": knowledge["corpus_sha256"]}
    if digest(raw) != index_hashes["v1"] or refs != knowledge["added"] or index_hashes != recorded["index_sha256"]:
        raise ValueError("The corpus differs from the archived comparison.")
    index = {"corpus_sha256": index_hashes["current"], "embedding_precision": EMBEDDING_PRECISION}
    if (not DEEPSEEK_API_KEY or CHROMA_DIR.name != SUPPLEMENTED_INDEX
            or read_json(CHROMA_DIR / "evaluation_manifest.json") != index):
        raise ValueError("Use the original supplemented index and model credentials.")
    if (DEEPSEEK_MODEL, EMBEDDING_PRECISION, TOP_K) != (
        recorded["model_requested"], recorded["embedding_precision"], recorded["v1_global_top_k"],
    ):
        raise ValueError("Model, encoding precision or retrieval limit differs.")

    latex_regressions = regression_output == LATEX_OUT
    baseline = {
        CT02_GEOMETRY_OUT: CITATION_SYNTHESIS_OUT / "responses.json",
        CITATION_SYNTHESIS_OUT: FINAL_ACCEPTANCE_OUT / "responses.json",
        FINAL_ACCEPTANCE_OUT: ARRANGEMENT_OUT / "responses.json",
        ARRANGEMENT_OUT: PACKET_SOURCE_OUT / "responses.json",
        PACKET_SOURCE_OUT: PACKET_STABILITY_OUT / "responses.json",
        PACKET_STABILITY_OUT: PACKET_OUT / "responses.json",
        PACKET_OUT: TRIG_OUT / "responses.json",
        TRIG_OUT: CITATION_RECHECK_OUT / "responses.json",
        CITATION_RECHECK_OUT: PLAIN_MATH_OUT / "responses.json",
        PLAIN_MATH_OUT: STABILITY_OUT / "responses.json",
        STABILITY_OUT: LATEX_OUT / "responses.json",
        LATEX_OUT: SEATING_OUT / "responses.json",
    }.get(regression_output, LAST_VERIFIED)
    previous = read_json(baseline)["settings"]
    previous_corpus = (previous["index_sha256"]["current"] if baseline != LAST_VERIFIED
                       else previous["corpus_sha256"])
    sources = {name: digest((ROOT / name).read_bytes()) for name in previous["source_sha256"]}
    if arrangement_recheck:
        module = "src/rag/arrangement_probability.py"
        sources[module] = digest((ROOT / module).read_bytes())
    changed = {name for name, value in sources.items() if value != previous["source_sha256"].get(name)}
    expected_changes = (
        {"src/rag/teaching.py"}
        if regression_output in {SEATING_OUT, LATEX_OUT, PLAIN_MATH_OUT, TRIG_OUT, PACKET_OUT, PACKET_SOURCE_OUT,
                                 CITATION_SYNTHESIS_OUT, CT02_GEOMETRY_OUT}
        else set()
    )
    if regression_output in {PLAIN_MATH_OUT, PACKET_OUT, PACKET_SOURCE_OUT}:
        expected_changes.add("src/rag/generator.py")
    if arrangement_recheck:
        expected_changes.update({"src/rag/generator.py", module})
    if changed != expected_changes or index["corpus_sha256"] != previous_corpus:
        raise ValueError("Source or corpus fingerprints differ from the expected implementation.")
    settings = {
        "cases_sha256": digest(CITATION_CASES.read_bytes()), "index_sha256": index_hashes,
        "source_sha256": sources, "model_requested": DEEPSEEK_MODEL,
        "temperature": recorded["temperature"], "embedding_precision": EMBEDDING_PRECISION,
        "v1_global_top_k": TOP_K, "sympy": False, "serial": True, "run_arms": ["current"],
        "historical_responses_sha256": digest((CITATION_RUN / "responses.json").read_bytes()),
        "xd05_source_sha256": digest((XD / "responses.json").read_bytes()),
        "lc02_source_sha256": digest((LC / "responses.json").read_bytes()), "lc02_packet_sha256": packet["sha256"],
    }
    output_dir = regression_output or OUT
    if packet_stability or packet_recheck or trig_recheck:
        frontend_sha = digest((ROOT / "app/index.html").read_bytes())
        if frontend_sha != previous["frontend_sha256"]:
            raise ValueError("The frontend differs from the recorded regression.")
        settings.update(frontend_sha256=frontend_sha, request_order=[case["id"] for case in requests])
        if packet_stability:
            prior_key = {
                ARRANGEMENT_OUT: "prior_packet_source_responses_sha256",
                PACKET_SOURCE_OUT: "prior_stability_responses_sha256",
            }.get(regression_output, "prior_packet_responses_sha256")
            settings[prior_key] = digest(baseline.read_bytes())
            settings["record_completion_text"] = True
        elif packet_recheck:
            settings["prior_trig_responses_sha256"] = digest(baseline.read_bytes())
        else:
            settings.update(citation_responses_sha256=digest(baseline.read_bytes()),
                            stability_responses_sha256=digest((PLAIN_MATH_OUT / "responses.json").read_bytes()))
    elif citation_synthesis or ct02_geometry:
        frontend_sha = digest((ROOT / "app/index.html").read_bytes())
        if frontend_sha != previous["frontend_sha256"]:
            raise ValueError("The frontend differs from the previous acceptance.")
        settings.update(previous_acceptance_sha256=digest(baseline.read_bytes()), frontend_sha256=frontend_sha,
                        request_order=[case["id"] for case in requests], record_completion_text=True)
    elif citation_recheck or final_acceptance:
        frontend_sha = digest((ROOT / "app/index.html").read_bytes())
        if frontend_sha != previous["frontend_sha256"]:
            raise ValueError("The frontend differs from the recorded LC-02 and XD-05 runs.")
        previous_citations = CITATION_RECHECK_OUT / "responses.json" if final_acceptance else RESPONSES
        stability_dir = ARRANGEMENT_OUT if final_acceptance else PLAIN_MATH_OUT
        settings.update(previous_acceptance_sha256=digest(previous_citations.read_bytes()),
                        stability_responses_sha256=digest(baseline.read_bytes()),
                        stability_browser_sha256=digest((stability_dir / "browser_results.json").read_bytes()),
                        frontend_sha256=frontend_sha, request_order=[case["id"] for case in requests])
        if final_acceptance:
            settings.update(record_completion_text=True,
                            stability_replay_sha256=digest((stability_dir / "historical_replay.json").read_bytes()))
    elif stability:
        baseline_field = "previous_stability_sha256" if regression_output == PLAIN_MATH_OUT else "previous_latex_sha256"
        settings[baseline_field] = digest(baseline.read_bytes())
        settings.update(frontend_sha256=digest((ROOT / "app/index.html").read_bytes()),
                        request_order=[case["id"] for case in requests])
    elif latex_regressions:
        settings["previous_seating_sha256"] = digest(baseline.read_bytes())
    elif regression_output:
        settings["previous_acceptance_sha256"] = digest(RESPONSES.read_bytes())
    compare(requests, base, additions, settings, CHROMA_DIR, output_dir, inspect_messages=inspect,
            allow_response_errors=True, arms=("current",), record_completion_text=settings.get("record_completion_text", False))

    result = read_json(output_dir / "responses.json")
    models = {
        c["model"] for item in history["items"].values()
        for arm in item["arms"].values() for row in arm for c in row["completions"]
    }
    current_models = {c["model"] for item in result["items"].values()
                      for row in item["arms"]["current"] for c in row["completions"]}
    if current_models != models:
        raise ValueError("The historical and current requests used different served models.")


def aligned_scores(suite, history, review, current, current_review):
    items = {}
    annotations = {}
    old_marks = {c["id"]: c["arms"] for c in review["items"]}
    new_marks = {c["id"]: c for c in current_review["items"]}
    if new_marks.keys() != {c["id"] for c in suite["cases"]} or len(new_marks) != len(current_review["items"]):
        raise ValueError("Annotations must cover the six cases exactly once.")

    for case in suite["cases"]:
        key = case["id"]
        old = history["items"][key]["arms"]
        new = current["items"][key]["arms"]["current"]
        if new[0]["query"] != old["v1"][0]["query"] or new[0]["query"] != old["current"][0]["query"]:
            raise ValueError(f"Questions differ between runs: {key}.")
        items[key] = {"arms": {"v1": old["v1"], "before": old["current"], "current": new}}
        marks = old_marks[key]
        annotations[key] = {"arms": {"v1": marks["v1"], "before": marks["current"], "current": new_marks[key]}}
    return scores_by_attempt(suite["cases"], {"items": items}, annotations, first_pass=True, arms=SCORE_ARMS)


def score(suite, history):
    current = read_json(RESPONSES)
    review = read_json(CITATION_RUN / "review.json")
    new_review = read_json(REVIEW)
    cases_sha = digest(CITATION_CASES.read_bytes())
    baseline_sha = digest((CITATION_RUN / "responses.json").read_bytes())
    if (review["responses_sha256"] != baseline_sha or current["settings"]["historical_responses_sha256"] != baseline_sha
            or new_review["responses_sha256"] != digest(RESPONSES.read_bytes())
            or any(data["cases_sha256"] != cases_sha for data in (review, new_review, current["settings"]))):
        raise ValueError("A rubric or response file changed after the citation scores were annotated.")
    result = aligned_scores(suite, history, review, current, new_review)
    stored = read_json(CITATION_RUN / "metrics.json")["first_pass"]["arms"]
    for old, name in (("v1", "v1"), ("current", "before")):
        for key in ("tp", "fp", "fn", "precision", "recall", "f1"):
            if stored[old][key] != result["arms"][name][key]:
                raise ValueError("Rescored historical results do not match the archived metrics.")

    changes = {}
    for row in result["cases"]:
        key = row["id"]
        previous, = history["items"][key]["arms"]["current"]
        latest, = current["items"][key]["arms"]["current"]
        before, after = ({(m["step"], m["evidence_id"]): m for m in row["arms"][arm]["missed"]}
                         for arm in ("before", "current"))
        changes[key] = {
            "same_ordered_candidates_as_before": latest["retrieved"] == previous["retrieved"],
            "recovered": [before[pair] for pair in sorted(before.keys() - after.keys())],
            "new_misses": [after[pair] for pair in sorted(after.keys() - before.keys())],
        }

    lc, = current["items"]["LC-02"]["arms"]["current"]
    completions = []
    for c in lc["completions"]:
        audit = c["input_audit"]["long_packet"]
        tokens = c.get("prompt_tokens")
        completions.append({
            "prompt_tokens": tokens, "over_32768": tokens > THRESHOLD if tokens is not None else None,
            "packet_complete": audit["packet_occurrences"] == 1
            and audit["packet_sha256"] == current["settings"]["lc02_packet_sha256"],
        })
    write_json(OUT / "metrics.json", {
        "cases_sha256": cases_sha, "responses_sha256": digest(RESPONSES.read_bytes()),
        "metric": "first-request micro over (case, semantic step, document ID)",
        **result, "changes": changes, "long_context": completions,
        "regression_review": new_review["regressions"],
    })


def score_citation_recheck(suite, output_dir=CITATION_RECHECK_OUT, previous_dir=OUT):
    sys.path.insert(0, str(ROOT))
    from src.rag.teaching import EVIDENCE_REFERENCE, render_steps

    responses_path = output_dir / "responses.json"
    previous_path = previous_dir / "responses.json"
    current = read_json(responses_path)
    previous = read_json(previous_path)
    previous_review = read_json(previous_dir / "review.json")
    review = read_json(output_dir / "review.json")
    cases_sha = digest(CITATION_CASES.read_bytes())
    responses_sha = digest(responses_path.read_bytes())
    previous_sha = digest(previous_path.read_bytes())
    if (review["responses_sha256"] != responses_sha or previous_review["responses_sha256"] != previous_sha
            or current["settings"]["previous_acceptance_sha256"] != previous_sha
            or any(data["cases_sha256"] != cases_sha for data in (review, previous_review, current["settings"]))):
        raise ValueError("The rubric or a reviewed response file changed.")

    ids = [case["id"] for case in suite["cases"]]
    annotations = {}
    for arm, marked in (("previous", previous_review), ("current", review)):
        marks = {item["id"]: item for item in marked["items"]}
        if marks.keys() != set(ids) or len(marked["items"]) != len(ids):
            raise ValueError(f"Review must cover the six cases exactly once: {arm}.")
        annotations[arm] = marks

    items, reviews, changes = {}, {}, {}
    for key in ids:
        old, = previous["items"][key]["arms"]["current"]
        new, = current["items"][key]["arms"]["current"]
        if old["query"] != new["query"] or old["level_requested"] != new["level_requested"]:
            raise ValueError(f"The new request differs from the previous one: {key}.")
        items[key] = {"arms": {"previous": [old], "current": [new]}}
        reviews[key] = {"arms": {arm: marks[key] for arm, marks in annotations.items()}}
        new_inputs = new["completions"]
        visible, _, _ = render_steps(old["steps"], old["next_question"], set(old["retrieved_evidence_ids"]))
        changes[key] = {
            "same_ordered_candidates": old["retrieved"] == new["retrieved"],
            "same_reference_text": bool(new_inputs) and all(
                c["input_audit"]["reference_context"] == old["completions"][-1]["input_audit"]["reference_context"]
                for c in new_inputs
            ),
            "force_seating_retry": any(c["input_audit"].get("seating_probability_retry", False) for c in new_inputs),
            "previous_visible_evidence_preserved_by_current_formatter": (
                EVIDENCE_REFERENCE.findall(old["answer"]) == EVIDENCE_REFERENCE.findall(visible)
            ),
        }
    scored = scores_by_attempt(suite["cases"], {"items": items}, reviews, first_pass=True,
                               arms=("previous", "current"))
    saved = read_json(previous_dir / "metrics.json")["arms"]["current"]
    for key in ("tp", "fp", "fn", "precision", "recall", "f1"):
        if scored["arms"]["previous"][key] != saved[key]:
            raise ValueError("Rescored baseline does not match the previous acceptance.")

    write_json(output_dir / "metrics.json", {
        "cases_sha256": cases_sha,
        "responses_sha256": responses_sha,
        "previous_responses_sha256": previous_sha,
        "metric": "first-request micro over (case, semantic step, document ID)",
        **scored, "checks": changes,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--audit-only", action="store_true")
    modes.add_argument("--score", action="store_true")
    regressions = parser.add_mutually_exclusive_group()
    regressions.add_argument("--seating-regressions", dest="regression_output", action="store_const", const=SEATING_OUT)
    regressions.add_argument("--latex-regressions", dest="regression_output", action="store_const", const=LATEX_OUT,
                             help="Replay XD-05 and LC-02 after the formula delimiter fix.")
    regressions.add_argument("--lc02-stability", dest="regression_output", action="store_const", const=STABILITY_OUT,
                             help="Replay LC-02 three times in a row, then XD-05.")
    regressions.add_argument("--lc02-plain-math", dest="regression_output", action="store_const", const=PLAIN_MATH_OUT,
                             help="Replay the stability set after adding plain formula rendering.")
    regressions.add_argument("--citation-recheck", dest="regression_output", action="store_const",
                             const=CITATION_RECHECK_OUT, help="Replay the six citation cases on the accepted build.")
    regressions.add_argument("--trig-rendering", dest="regression_output", action="store_const", const=TRIG_OUT,
                             help="Replay CT-02, LC-02 and XD-05 after the trigonometry formatting fix.")
    regressions.add_argument("--packet-locators", dest="regression_output", action="store_const", const=PACKET_OUT,
                             help="Replay LC-02, CT-02 and XD-05 after labeling student-supplied sources.")
    regressions.add_argument("--packet-locator-stability", dest="regression_output", action="store_const",
                             const=PACKET_STABILITY_OUT, help="Repeat LC-02 three times and save each raw completion.")
    regressions.add_argument("--packet-source-validation", dest="regression_output", action="store_const",
                             const=PACKET_SOURCE_OUT, help="Replay the stability set after validating packet sources.")
    regressions.add_argument("--arrangement-probability", dest="regression_output", action="store_const",
                             const=ARRANGEMENT_OUT, help="Replay LC-02 three times with the exact probability check.")
    regressions.add_argument("--final-acceptance", dest="regression_output", action="store_const",
                             const=FINAL_ACCEPTANCE_OUT, help="Replay the six citation cases and XD-05 on the accepted build.")
    regressions.add_argument("--citation-synthesis", dest="regression_output", action="store_const",
                             const=CITATION_SYNTHESIS_OUT, help="Replay the six cases after removing redundant synthesis citations.")
    regressions.add_argument("--ct02-geometry", dest="regression_output", action="store_const",
                             const=CT02_GEOMETRY_OUT, help="Repeat the original CT-02 to check geometry labels and formulas.")
    args = parser.parse_args()
    if args.score and args.regression_output not in {None, CITATION_RECHECK_OUT, FINAL_ACCEPTANCE_OUT,
                                                     CITATION_SYNTHESIS_OUT}:
        parser.error("--score applies to the six citation cases only")
    citation_suite = read_json(CITATION_CASES)
    history = read_json(CITATION_RUN / "responses.json")
    if digest(CITATION_CASES.read_bytes()) != history["settings"]["cases_sha256"]:
        raise ValueError("The original citation suite has changed.")
    if args.score and args.regression_output == CITATION_SYNTHESIS_OUT:
        score_citation_recheck(citation_suite, output_dir=CITATION_SYNTHESIS_OUT, previous_dir=FINAL_ACCEPTANCE_OUT)
    elif args.score and args.regression_output == FINAL_ACCEPTANCE_OUT:
        score_citation_recheck(citation_suite, output_dir=FINAL_ACCEPTANCE_OUT, previous_dir=CITATION_RECHECK_OUT)
    elif args.score and args.regression_output == CITATION_RECHECK_OUT:
        score_citation_recheck(citation_suite)
    elif args.score:
        score(citation_suite, history)
    else:
        live(citation_suite, history, args.audit_only, regression_output=args.regression_output)
