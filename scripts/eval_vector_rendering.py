"""Replay the archived O-LC-02 vector formula through the teaching renderer."""

import sys

from eval_teaching_knowledge import read_json
from independent_eval_data import ROOT, digest, write_json

sys.path.insert(0, str(ROOT))

from src.rag.teaching import packet_entries, parse_steps, render_steps

EVAL = ROOT / "data" / "eval"
OUT = EVAL / "vector_rendering"
CASE = "O-LC-02"
EQUATION = r"\overrightarrow{BA} \cdot \overrightarrow{BO} = 0"
OLD_FORMULA = r"\overrightarrow${BA} \cdot$ \overrightarrow${BO} = 0$"


def replay():
    previous = EVAL / "open_long_recheck" / "sequence_ratios" / "responses.json"
    recorded = read_json(previous)
    row, = recorded["items"][CASE]["arms"]["current"]
    old_sources = recorded["settings"]["source_sha256"]
    sources = {name: digest((ROOT / name).read_bytes()) for name in old_sources}
    if {name for name in sources if sources[name] != old_sources[name]} != {"src/rag/teaching.py"}:
        raise ValueError("Only the teaching formatter should differ from the archived run.")
    model_reply = row["completions"][-1]["response_text"]
    steps, followup = parse_steps(model_reply, "explain", 3)
    manifest = read_json(EVAL / "open_backend" / "packet_manifest.json")
    spec = next(packet for packet in manifest["packets"] if packet["id"] == CASE)
    packet = (EVAL / "open_backend" / spec["file"]).read_bytes()
    if digest(packet) != spec["sha256"]:
        raise ValueError("The original packet changed.")
    entries = packet_entries([packet.decode("utf-8")])
    available = {doc["id"] for doc in row["retrieved"]}
    answer, checked, unresolved = render_steps(steps, followup, available, packet=entries)
    formula = "$" + EQUATION + "$"
    old = row["steps"][0]["text"]
    if (OLD_FORMULA not in old or checked[0]["text"] != old.replace(OLD_FORMULA, formula)
            or checked[1:] != row["steps"][1:] or unresolved != row["unresolved_evidence_ids"]
            or answer != row["answer"].replace(OLD_FORMULA, formula)):
        raise ValueError("The replay must repair only the split equation and preserve all other steps and citations.")

    existing = r"已有 \(\vec{u}\cdot\vec{v}=0\) 和 $\overleftarrow{AB}$。"
    mixed_steps = [{"text": r"向量 " + EQUATION + "。" + existing, "evidence_ids": []}]
    mixed, _, _ = render_steps(mixed_steps, "", set())
    if mixed != "第1步：向量 " + formula + "。" + existing:
        raise ValueError("An existing vector delimiter changed.")
    doc = {key: row[key] for key in ("mode", "teaching", "retrieval", "citations", "unresolved_evidence_ids")}
    doc.update(answer=answer, steps=checked)
    fixtures = [
        {"id": CASE, "query": row["query"], "response": doc,
         "expectedMathContains": [EQUATION, "A + B - C = 8.5 + 8 - 3 = 13.5"],
         "expectedSteps": [{"number": index, "text": anchor["locator"]}
                           for index, anchor in enumerate(spec["anchors"], 1)],
         "expectedCitations": [{"number": index, "ids": step["evidence_ids"]}
                               for index, step in enumerate(row["steps"], 1)]},
        {"id": "vector-delimiters", "query": "核对已有定界符和裸写的向量公式。",
         "response": {"mode": "explain", "teaching": "stepwise", "answer": mixed, "citations": []},
         "expectedMath": [EQUATION, r"\vec{u}\cdot\vec{v}=0", r"\overleftarrow{AB}"]},
    ]
    regression = read_json(EVAL / "packet_source_validation" / "browser_fixtures.json")
    fixtures.extend(item for item in regression if item["id"] in {"CT-02", "LC-02-1"})
    write_json(OUT / "browser_fixtures.json", fixtures)
    write_json(OUT / "replay.json", {"id": CASE, "archived_response_sha256": digest(previous.read_bytes()),
                                    "source_sha256": sources, "packet_sha256": spec["sha256"], "before": OLD_FORMULA,
                                    "after": formula, "other_steps_unchanged": True,
                                    "citations": [s["evidence_ids"] for s in checked], "final": "27/2"})


if __name__ == "__main__":
    replay()
