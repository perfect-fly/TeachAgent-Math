"""Rebuild v3 data beside the v2 snapshot. Student records live in a separate file."""

import json
import os
import random
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.learning.corpus import DATA, KG, digest, load_questions
from src.learning.graph import graph
from src.learning.tagging import Tagger, metadata

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE nodes(id TEXT PRIMARY KEY,name TEXT,stage TEXT,block TEXT,type TEXT,source TEXT,details TEXT);
CREATE TABLE edges(src TEXT REFERENCES nodes,dst TEXT REFERENCES nodes,type TEXT,evidence TEXT,PRIMARY KEY(src,dst,type));
CREATE INDEX predecessors ON edges(dst,type);
CREATE TABLE questions(id TEXT PRIMARY KEY, source TEXT, qno TEXT, year TEXT, qtype TEXT, stem_hash TEXT,
    question TEXT,solution TEXT,answer TEXT,choice TEXT,flags TEXT,practice INTEGER,UNIQUE(source,qno));
CREATE TABLE document_mapping(question_id TEXT PRIMARY KEY REFERENCES questions,doc_id TEXT UNIQUE);
CREATE TABLE question_kp(question_id TEXT REFERENCES questions,kp_id TEXT REFERENCES nodes,role TEXT,score INTEGER,
    evidence TEXT,PRIMARY KEY(question_id,kp_id));
CREATE INDEX skill_questions ON question_kp(kp_id,role);
CREATE UNIQUE INDEX one_primary ON question_kp(question_id) WHERE role='primary';
CREATE TABLE question_meta(question_id TEXT PRIMARY KEY REFERENCES questions,difficulty INTEGER,bloom INTEGER,method TEXT);
CREATE TABLE subquestions(parent_id TEXT REFERENCES questions,part INTEGER,stem TEXT,answer TEXT,
    labels TEXT,PRIMARY KEY(parent_id,part));
CREATE TABLE manifest(name TEXT PRIMARY KEY,value TEXT);
"""


def enc(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_lines(folder, name, rows):
    with (folder / (name + ".jsonl")).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(enc(row) + "\n")


def evaluate(keys, results):
    common = set(keys) & set(results)
    pairs = [(keys[k], results[k]) for k in sorted(common)]
    return {
        "size": len(common),
        "top1": sum(bool(v) and v[0] == x for x, v in pairs),
        "top3": sum(x in v for x, v in pairs),
        "missing": len(keys) - len(common),
    }


def build(folder):
    raw = (DATA / "processed/knowledge_raw.json").read_text(encoding="utf-8-sig")
    nodes, edges, structure = graph(json.loads(raw))
    qs, report = load_questions()
    db = sqlite3.connect(folder / "kg.sqlite")
    db.executescript(SCHEMA)
    db.executemany(
        "INSERT INTO nodes VALUES (?,?,?,?,?,?,?)",
        [(n["id"], n["name"], n["stage"], n["block"], n["type"], n["source"], enc(n)) for n in nodes],
    )
    db.executemany(
        "INSERT INTO edges VALUES (?,?,?,?)", [(e["src"], e["dst"], e["type"], e["evidence"]) for e in edges]
    )
    tagger = Tagger(nodes)
    tags, meta, parts = [], [], []
    used = set()
    eligible = defaultdict(list)
    keyset = defaultdict(set)
    for q in qs:
        if q["choice"]:
            keyset[q["stem_hash"]].add(q["choice"])
    for q in reversed(qs):
        uid = q["id"]
        m = metadata(q)
        row = tagger.classify(q)
        if q["stem_hash"] in used or len(keyset[q["stem_hash"]]) > 1 or q["year"] < "1995":
            row["practice"] = False
        if row["practice"]:
            used.add(q["stem_hash"])
            eligible[row["labels"][0]["name"]].append(uid)
        tags.append(row)
        meta.append(m)
        db.execute(
            "INSERT INTO questions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                uid,
                q["source"],
                q["qno"],
                q["year"],
                q["qtype"],
                q["stem_hash"],
                q["question"],
                q["solution"],
                q["answer"],
                q["choice"],
                enc(q["flags"]),
                row["practice"],
            ),
        )
        if q["doc_id"]:
            db.execute("INSERT INTO document_mapping VALUES (?,?)", (uid, q["doc_id"]))
        db.execute(
            "INSERT INTO question_meta VALUES (?,?,?,?)", (uid, m["difficulty"], m["bloom"], m["method"])
        )
        for label in row["labels"]:
            db.execute(
                "INSERT INTO question_kp VALUES (?,?,?,?,?)",
                (uid, label["kp_id"], label["role"], label["score"], label["evidence"]),
            )
        for ch in q["children"]:
            small = tagger.classify(dict(q, question=ch["stem"], solution="", choice=None))["labels"]
            parts.append({"question_id": uid, **ch, "local_labels": small})
            db.execute(
                "INSERT INTO subquestions VALUES (?,?,?,?,?)",
                (uid, ch["number"], ch["stem"], ch["answer"], enc(small)),
            )
    pilot = json.loads((ROOT / "scripts/kg_pilot_reference.json").read_text(encoding="utf-8"))
    results = {t["question_id"]: [x["name"] for x in t["labels"]] for t in tags}
    report.update(
        structure=structure,
        raw_digest=digest(raw),
        practice=len(used),
        skills={k: len(v) for k, v in sorted(eligible.items())},
        coverage=Counter(t["status"] for t in tags),
        by_kp=Counter(k["kp_id"] for t in tags for k in t["labels"]),
        difficulty=Counter(m["difficulty"] for m in meta),
        bloom=Counter(m["bloom_name"] for m in meta),
        pilot=evaluate(pilot, results),
        conflicting_keys=sum(len(v) > 1 for v in keyset.values()),
    )
    test_path = ROOT / "scripts/kg_holdout_reference.json"
    if test_path.exists():
        test = json.loads(test_path.read_text(encoding="utf-8"))
        if set(test) & set(pilot):
            raise ValueError("test overlap")
        report["holdout"] = evaluate(test, results)
        report["holdout"]["still_eligible"] = sum(t["practice"] and t["question_id"] in test for t in tags)
    if (
        db.execute("PRAGMA foreign_key_check").fetchone()
        or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
    ):
        raise RuntimeError("sqlite validation failed")
    db.execute("INSERT INTO manifest VALUES ('v2_sha256',?)", (report["v2_sha256"],))
    db.commit()
    db.close()
    write_lines(folder, "nodes", nodes)
    write_lines(folder, "edges", edges)
    write_lines(folder, "questions", qs)
    write_lines(folder, "subquestions", parts)
    write_lines(folder, "question_kp", tags)
    write_lines(folder, "question_meta", meta)
    review = [
        {"id": uid, "primary": results[uid][0] if results[uid] else None, "reference": name}
        for uid, name in pilot.items()
    ]
    write_lines(folder, "pilot100", review)
    rng = random.Random(31492)
    subset = [t["question_id"] for t in tags if t["labels"] and t["question_id"] not in pilot]
    rng.shuffle(subset)
    write_lines(folder, "sample2000", ({"question_id": uid, "names": results[uid]} for uid in subset[:2000]))
    (folder / "00_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({k: v for k, v in report.items() if k not in ("by_kp", "structure")}, ensure_ascii=False)
    )


def main():
    KG.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=KG) as tmp:
        folder = Path(tmp)
        build(folder)
        for path in sorted(folder.iterdir(), key=lambda p: p.name == "kg.sqlite"):
            os.replace(path, KG / path.name)


if __name__ == "__main__":
    main()
