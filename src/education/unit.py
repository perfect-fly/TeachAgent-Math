"""Common selection rules for the simulator and the separate local classroom demo."""

from collections import Counter
from src.learning.policy import Decision, choose, streak, support
from src.learning.bkt import DEFAULT
from .cards import CARDS

GOALS = ("交集", "并集", "函数奇偶性", "直线与圆的位置关系", "椭圆的离心率", "等比数列前 n 项和公式")
FOUNDATIONS = ("定义域", "等比数列通项公式")
EXAMS = {
    "apply": (
        "Q2019-7ee609193399c47c",
        "Q2025-0f796cfbc955bb44",
        "Q2015-445f847c5e0d8aa0",
        "Q2019-a296d09bb041ab34",
        "Q2013-2c9bafd2f6f49ada",
    ),
    "analyze": (
        "Q2008-4cc1a14d6376e773",
        "Q2005-e9931cdcd5c3dac9",
        "Q2004-d832fb7056ec8e8a",
        "Q2008-37b57e82c8bb120c",
        "Q2008-11f3860c4ade7427",
    ),
    "intro": (
        "Q2018-6e587692a8f375fe",
        "Q2019-8d317d4171e3ac78",
        "Q2021-668e43c38101f63e",
        "Q2021-c1c5c9c6a7e1a0a6",
        "Q2021-d24fc2670b267aeb",
    ),
}
RESERVED = frozenset(q for block in EXAMS.values() for q in block)
# Exclude a near-duplicate and a mathematically disputed item from all arms.
EXCLUDED = RESERVED | {"Q2010-aaadabe19c32163d", "Q2012-2631647c6263e6f2"}


class Unit:
    def __init__(self, service):
        self.names = {s["id"]: s["name"] for s in service.skills if s["name"] in GOALS + FOUNDATIONS}
        self.targets = {k for k in self.names if self.names[k] in GOALS}
        self.intro = service.intro
        self.parents = {
            k: [p for p in ps if p in self.names] for k, ps in service.parents.items() if k in self.names
        }
        self.exam = {tag: [service.items[q] for q in ids] for tag, ids in EXAMS.items()}
        self.pool = {k: [] for k in self.names}
        for q in service.items.values():
            if q["kp"] in self.names and q["id"] not in EXCLUDED:
                self.pool[q["kp"]].append(q)
        if len(RESERVED) != 15 or RESERVED & CARDS.keys():
            raise ValueError("Test overlap")
        for cat, rows in self.exam.items():
            assert [self.names[q["kp"]] for q in rows] == (
                ["交集"] * 5 if cat == "intro" else list(GOALS[1:])
            )
            assert all(q["bloom"] == (4 if cat == "analyze" else 3) for q in rows)
        assert len(self.targets) == 6 and all(len(v) >= 5 for v in self.pool.values())
        assert set(CARDS) <= {q["id"] for pool in self.pool.values() for q in pool}

    def select(self, options, state, past, arm, *, old=False, manual=None, skip=False):
        if arm not in ("A", "B", "C", "D", "E"):
            raise ValueError(arm)
        if old:
            return choose(options, state, past, self.parents, self.intro, arm=arm)
        used = Counter(r["kp"] for r in past)
        goals = {k: v for k, v in options.items() if k in self.targets and used[k] < 5}
        last = past[0] if past else None
        prev = last["kp"] if last else None
        if manual is not None or skip:
            key = manual or prev
            if key in options:
                goals = {key: options[key]}
                manual = key
        if not goals:
            goals = options.copy()
        # Foundations enter through a prerequisite transition, not through the fixed order.
        if (
            not manual
            and arm != "A"
            and len(past) >= 2
            and prev == past[1]["kp"]
            and (not last["independent"] or not last["correct"])
        ):
            for key in self.parents.get(prev, ()):
                if (
                    key not in self.targets
                    and used[key] < 2
                    and key in options
                    and (
                        state.get(key, (0, 0))[0] < 0.65
                        if arm == "E"
                        else not next(
                            (x["correct"] for x in past if x["kp"] == key and x["independent"]), False
                        )
                    )
                ):
                    return Decision(
                        min(options[key], key=lambda q: (q["difficulty"], -int(q["year"]), q["id"])),
                        "先核对上一题需要的基础步骤，再回到目标考点。",
                        self.level(key, past, state, arm),
                        "prereq",
                    )
        if (
            prev in goals
            and arm in "CDE"
            and last["qid"] in CARDS
            and (not last["independent"] or not last["correct"])
        ):
            basic = [q for q in goals[prev] if q["bloom"] == 3]
            if basic:
                return Decision(
                    min(
                        basic,
                        key=lambda q: (abs(q["difficulty"] - max(1, last["difficulty"] - 1)), q["id"]),
                    ),
                    "先独立做一次同考点的基础步骤。",
                    self.level(prev, past, state, arm),
                    "remedy",
                )
        if (
            not skip
            and arm in "CDE"
            and prev in goals
            and streak(past, prev)
            and (arm != "E" or state.get(prev, (0, 0))[0] >= 0.8)
        ):
            advanced = [q for q in goals[prev] if q["id"] in CARDS and q["bloom"] == 4]
            if advanced:
                q = min(advanced, key=lambda q: (abs(q["difficulty"] - last["difficulty"]), q["id"]))
                gap = q["difficulty"] - last["difficulty"]
                if abs(gap) <= 1:
                    return Decision(q, "两次独立答对，试着分析条件之间的关系。", 1, "challenge")
                bridge = [
                    v
                    for v in goals[prev]
                    if v["bloom"] == 3 and v["difficulty"] == last["difficulty"] + (1 if gap > 0 else -1)
                ]
                if bridge:
                    return Decision(
                        min(bridge, key=lambda r: r["id"]), "先过渡一星，再尝试分析题。", 1, "bridge"
                    )
        # Base chooser retains its weak-skill review and BKT thresholds. Prevent bypassing the gate.
        eligible = (
            {k: ([q for q in v if q["bloom"] == 3] or v) for k, v in goals.items()}
            if arm in "CDE"
            else goals
        )
        return choose(eligible, state, past, {}, self.intro, arm=arm, manual=manual, skip=skip)

    @staticmethod
    def level(k, past, state, arm):
        p, n = state.get(k, (DEFAULT.prior, 0))
        last = next((x["correct"] for x in past if x["kp"] == k and x["independent"]), None)
        return support(arm, p, n, last == 0)
