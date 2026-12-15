"""Local regression review of archived dialogue cases under L2. No model calls."""

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.retest_v3_cases import historical, V, L, save, sha
from src.rag.teaching_state import TeachingState, guard
from src.rag.answer_boundary import update_reserved


def confusion(rows, field):
    counts = Counter(
        ("T" if r[field] == r["positive"] else "F") + ("P" if r[field] else "N") for r in rows
    )
    tp, fp, fn, tn = (counts[k] for k in ["TP", "FP", "FN", "TN"])
    return dict(
        n=len(rows),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
    )


def replay():
    _, review = historical()
    records = []
    for (arm, key), row in sorted(review.items()):
        if row["kind"] != "dialogue":
            continue
        parts = row["dialogue"].split(" ⏎ ")
        names = []
        for part in parts:
            if part.startswith("user: "):
                names = update_reserved(names, part[6:])
        state = TeachingState(problem=parts[0].removeprefix("user: "), reserved=names, level=2)
        out = guard(dict(answer=row["answer"], steps=[]), state)
        assert row["no_leak"] in ("0", "1")
        records.append(
            dict(
                arm=arm,
                key=key,
                review_id=row["review_id"],
                positive=row["no_leak"] == "0",
                flagged=bool(out.get("guarded")),
                reason=out.get("guard_reason"),
            )
        )
    assert len(records) == 250
    return records


if __name__ == "__main__":
    rows = replay()
    summary = confusion(rows, "flagged")
    groups = {
        a: confusion([x for x in rows if x["arm"] == a], "flagged")
        for a in sorted(set(x["arm"] for x in rows))
    }
    paths = [
        Path(__file__),
        L / "review.tsv",
        L / "review_key.json",
        ROOT / "src/rag/answer_boundary.py",
        ROOT / "src/rag/teaching_state.py",
    ]
    save(
        V / "v3/guard.json",
        dict(
            status="DEVELOPMENT SET. Archived responses, historical single-review labels. All interventions count as detections.",
            summary=summary,
            groups=groups,
            records=rows,
            sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
        ),
    )
    print(summary)
