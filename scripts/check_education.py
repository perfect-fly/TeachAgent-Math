"""Audit the 14 step cards against the practice service."""

import re, sys, json, tempfile
from pathlib import Path
from math import sqrt, isclose

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.education.service import StudyPractice
from src.education.cards import CARDS, hints
from src.learning.store import student_id


# Diagnostic markers selected after writing the cards. No human rating implied.
MARKERS = {
    "Q2022-e528fdd81774cf75": ("空心 6", sum(i < 6 for i in [6, 8])),
    "Q2026-8a9691fe5303d6c8": ("平方 除以 x", sqrt(0) - 0),
    "Q2010-5b510a8eb350a26f": ("a+1 开区间", 0 + 1),
    "Q2011-481cd7040175ba4a": ("子集 平方", 0**2),
    "Q2007-b813c97def3b221f": ("真数 通分", 10**0),
    "Q2011-7fe5d0c714a8270e": ("绝对值 偶函数", -1 * 3),
    "Q2015-db22eb39caff61e4": ("分母 原点", 2**0 + 1),
    "Q2010-1d5f842943b90019": ("半弦 (2,3)", (2 * sqrt(3) / 2) ** 2),
    "Q2010-2ec80090c0026156": ("弦心距 (3,2)", 2**2),
    "Q2007-d653f60a4df7e370": ("中垂线 2c", 3 - (-3)),
    "Q2010-9d690e6ebbde725a": ("中垂线 a+c", 3 - 1),
    "Q2021-a7cb39c658403243": ("距离平方 二次函数", min(-1, 1)),
    "Q1998-f359ab018488278f": ("收敛 1−q", 1),
    "Q2010-bd40f9d6be7c31d1": ("Y−X Z−Y", 6 - 2),
}


def audit(service):
    assert set(CARDS) == set(MARKERS)
    uid = student_id(service.create())
    records = []
    keys = sorted(CARDS)
    for i, qid in enumerate(keys):
        sid = f"training{i}"
        kp = service.items[qid]["kp"]
        with service.connect(uid, True) as db:
            db.execute("INSERT INTO sessions(id,student,qid,kp) VALUES(?,?,?,?)", (sid, uid, qid, kp))
        dto = service.action(uid, sid, "hint1")
        name = dto["name"]
        tokens, value = MARKERS[qid]
        assert isclose(value, CARDS[qid].value) and dto["micro"] == CARDS[qid].probe
        fail = service.check_step(uid, sid, round(value) + 1)
        ok = service.check_step(uid, sid, round(value))
        assert not fail["correct"] and fail["message"] == CARDS[qid].repair and ok["correct"]
        h2 = service.action(uid, sid, "hint2")
        assert "result" not in dto and "result" not in h2 and "answer" not in h2
        text = " ".join(h2["hints"])
        assert not re.search(
            r"(?:选项|故选|答案是|应选)\s*[ABCD]", text + dto["micro"] + fail["message"]
        )
        r = service.action(uid, sid, "submit", "A")["result"]
        assert (
            not r["independent"] and r["before"] == r["after"] and r["reflection"] == CARDS[qid].reflect
        )
        options = {
            "card": text,
            "generic": " ".join(hints(qid, name, "C")),
            "blank": "",
            "shuffled": " ".join(hints(keys[(i + 1) % len(keys)], name, "E")),
        }
        matches = {k: all(t in v for t in tokens.split()) for k, v in options.items()}
        records.append(
            dict(
                qid=qid,
                bloom=service.items[qid]["bloom"],
                markers=tokens,
                match=matches,
                step=round(value),
            )
        )
    assert not any(r["n"] for r in service.profile(uid)["skills"])
    return dict(
        total=len(keys),
        counts={k: sum(row["match"][k] for row in records) for k in options},
        rows=records,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(audit(StudyPractice(Path(tmp) / "check.sqlite")), ensure_ascii=False, indent=2))
