"""Probe skill matching on archived v2 candidates. Do not change the online default."""

import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.learning.corpus import DATA, KG
from src.learning.tagging import Tagger


def load(name):
    return json.loads((DATA / "eval" / name).read_text(encoding="utf8"))


def replay(items, results, tagger, skills, prereq, weights):
    queries = {q["id"]: q["query"] for q in items["items"]}
    out = {w: dict(hit1=0, hit5=0, hit8=0, matched=0, total=len(queries)) for w in weights}
    for row in results["items"]:
        tags = tagger.classify(dict(id="-", question=queries[row["id"]], solution="", choice=None, flags=[]))
        names = {k["kp_id"] for k in tags["labels"]}
        parents = {p for k in names for p in prereq[k]}
        ranking = row["candidates"]["margin_1"]["rerank"]
        for weight, res in out.items():

            def priority(d, ranking=ranking, weight=weight, names=names, parents=parents):
                return ranking.index(d) - weight * (len(skills[d] & names) + 0.3 * len(skills[d] & parents))

            adjusted = sorted(ranking, key=priority)
            res["matched"] += bool(names)
            for n in (1, 5, 8):
                res["hit" + str(n)] += bool(set(adjusted[:n]) & set(row["evidence_ids"]))
    return out


def main():
    nodes = [json.loads(s) for s in (KG / "nodes.jsonl").read_text(encoding="utf8").splitlines()]
    tagger = Tagger(nodes)
    skills, prereq = defaultdict(set), defaultdict(set)
    db = sqlite3.connect((KG / "kg.sqlite").as_uri() + "?mode=ro", uri=True)
    sha = db.execute("SELECT value FROM manifest WHERE name='v2_sha256'").fetchone()[0]
    for doc, kp in db.execute(
        "SELECT m.doc_id,k.kp_id FROM question_kp k JOIN document_mapping m USING(question_id)"
    ):
        skills[doc].add(kp)
    for p, kp in db.execute("SELECT src,dst FROM edges WHERE type='prerequisite'"):
        prereq[kp].add(p)
    db.close()

    def evaluate(a, b, weights):
        items = load(a)
        baseline = load("retrieval_fusion_gate/" + b + "_results.json")
        if items["corpus_sha256"] != sha or baseline["corpus_sha256"] != sha:
            raise ValueError("v2 snapshot mismatch")
        return replay(items, baseline, tagger, skills, prereq, weights)

    dev = evaluate("retrieval_followup/development.json", "development", [0, 1.5, 3.5, 6.5])
    selected = max([1.5, 3.5, 6.5], key=lambda w: (dev[w]["hit8"], dev[w]["hit5"], dev[w]["hit1"], -w))
    fixed = evaluate("independent_retrieval/queries.json", "fixed60", [0, selected])
    report = {"dev": dev, "kg_weight": selected, "fixed60": fixed}
    (DATA / "eval/v3").mkdir(exist_ok=True)
    (DATA / "eval/v3/kg_retrieval.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
