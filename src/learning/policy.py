"""Offline and live recommendation share one deterministic decision function.

Inputs are pre-answer observations, newest first. No option keys or future
responses are needed. The baseline arm preserves the archived simulation protocol.
"""

from typing import NamedTuple

from .bkt import DEFAULT, recommend

HOLD = "Q2005-476f4728e2ee2cd0"
WARNING = "参考选项与完整范围存疑，暂停自动判分"
CHALLENGE = "同一考点最近两次均独立答对，掌握度估计达到 80%，试着分析条件之间的关系。"
# Question-specific scaffolds. The reflection prompt is released only after grading.
TASKS = {
    "Q2010-5b510a8eb350a26f": (
        "把两个集合画在数轴上。它们没有公共元素时，位置有几种可能？",
        "把绝对值条件化成开区间。分别比较左侧区间的右端点和右侧区间的左端点，再检验端点相等的情况。",
        "如果把两个开区间都改成闭区间，你的答案中哪两个边界需要改变？",
    ),
    "Q2015-db22eb39caff61e4": (
        "先不要解不等式。奇函数的定义域和零点能对参数作出什么限制？",
        r"若原点属于定义域，奇函数在这里应取什么值？确定参数后，令 $t=2^x$，按分母符号分情况讨论。",
        "取到分母的零点时发生了什么？解释为什么不能直接在不等式两边同乘分母。",
    ),
    "Q2011-826d5a7254318200": (
        "圆与准线相交要比较哪两段距离？其中哪一段可以用抛物线定义改写？",
        "先求焦点到准线的距离。再把圆半径换成动点到准线的距离，区分相交和相切。",
        "若改为圆与准线只有一个公共点，你会在哪一步改用等号？",
    ),
    "Q2010-1d5f842943b90019": (
        "把弦长一分为二。圆心、弦中点和一个交点构成什么图形？",
        r"设弦心距为 $d$，用 $d^2+(|MN|/2)^2=r^2$ 将弦长下界变成距离限制，再代入点到直线的距离。",
        "弦长增加时，圆心到直线的距离如何变化？等号在哪种情况下取得？",
    ),
    "Q2017-b2d7db3d830a888f": (
        "第二象限对横、纵坐标各有什么要求？",
        "先将复数乘积写成实部加虚部乘以虚数单位，再联立两个符号条件。注意坐标轴上的点。",
        "若只检查虚部，会把哪些不属于第二象限的点算进来？",
    ),
}


class Decision(NamedTuple):
    item: dict
    reason: str
    level: int
    kind: str


def streak(past, kp):
    recent = [r for r in past if r["kp"] == kp][:2]
    return len(recent) == 2 and all(r["independent"] and r["correct"] for r in recent)


def support(arm, p, n, last_error):
    if arm in ("E", "baseline"):
        return recommend(p, n)[0]
    return 2 if arm == "D" and last_error else 1


def choose(options, state, past, parents, intro, *, arm="E", manual=None, skip=False):
    """A fixed sequence, B + graph, C + Bloom, D + error rule, E + BKT."""
    if arm not in ("A", "B", "C", "D", "E", "baseline"):
        raise ValueError(arm)
    bkt = arm in ("E", "baseline")
    bloom = arm in ("C", "D", "E")
    latest = {}
    for a in past:
        if a["independent"]:
            latest.setdefault(a["kp"], a["correct"])

    def score(k):
        if bkt:
            return state.get(k, (0, 0))[0]
        if not latest.get(k):
            return 0
        return 1.0 if streak(past, k) else 0.7

    def decision(q, message, kind):
        k = q["kp"]
        p, n = state.get(k, (DEFAULT.prior, 0))
        return Decision(q, message, support(arm, p, n, k in latest and not latest[k]), kind)

    def rank(q, d):
        return (abs(q["difficulty"] - d), -int(q["year"]), q["id"])

    last = past[0] if past else None
    prev = last["kp"] if last else None
    # Only offer a reviewed transition after two unaided successes. Keep one
    # difficulty step at most between the last exercise and a challenge.
    if (
        bloom
        and not skip
        and prev in options
        and manual in (None, prev)
        and streak(past, prev)
        and (not bkt or score(prev) >= 0.8)
    ):
        candidates = [
            q for q in options[prev] if q["id"] in TASKS and q["bloom"] == 4 and 2 <= q["difficulty"] <= 4
        ]
        if candidates:
            goal = min(candidates, key=lambda q: rank(q, 3))
            delta = goal["difficulty"] - last["difficulty"]
            if abs(delta) <= 1:
                message = CHALLENGE if bkt else "同一考点最近两次均独立答对，试着分析条件之间的关系。"
                return decision(goal, message, "challenge")
            middle = [
                q
                for q in options[prev]
                if q["bloom"] == 3 and q["difficulty"] == last["difficulty"] + (1 if delta > 0 else -1)
            ]
            if middle:
                return decision(
                    min(middle, key=lambda q: rank(q, 3)),
                    "先用一道同考点应用题过渡，每次只调一级难度。",
                    "bridge",
                )

    if skip and prev in options:
        manual = prev
    if manual:
        kp = manual
        reason, kind = (
            ("先巩固同一考点，跳过的挑战不计分。", "skip") if skip else ("按你的选择练习", "manual")
        )
    elif not past:
        kp = intro if intro in options else next(iter(options))
        reason, kind = "先用一道基础题了解你的起点", "intro"
    elif arm == "A":
        return decision(
            min((q for pool in options.values() for q in pool), key=lambda q: rank(q, 1)),
            "按固定顺序练习",
            "fixed",
        )
    else:
        struggling = not last["correct"] or not last["independent"]
        repeat = len(past) > 1 and prev == past[1]["kp"]
        prereq = [k for k in parents.get(prev, ()) if k in options and score(k) < 0.65]
        if bloom and struggling and last["qid"] in TASKS and prev in options:
            kp = prev
            reason, kind = "把分析题拆开，先独立练一次同考点的基本方法。", "remedy"
        elif struggling and repeat and prereq:
            kp = prereq[0]
            reason, kind = "连续练习仍需帮助，先回到相关基础", "prereq"
        elif struggling and prev in options and not repeat:
            kp = prev
            reason, kind = "换一道同类题，试着独立完成", "retry"
        else:
            avoid = {a["kp"] for a in past[:2]} if repeat else set()
            weak = [k for k in state if score(k) < 0.75 and k in options and k not in avoid]
            if weak:
                kp = min(weak, key=lambda k: (score(k), k))
                reason, kind = "优先巩固独立作答中还不稳定的知识点", "weak"
            else:
                kp = min(options, key=lambda k: (k in avoid, state.get(k, (0, 0))[1], -len(options[k]), k))
                reason, kind = "穿插一个练习较少的知识点", "mix"
    p, n = state.get(kp, (DEFAULT.prior, 0))
    _, diff, target = recommend(p, n) if bkt else (1, 1 if not score(kp) else 2, 3)
    pool = options[kp]
    if arm == "baseline":
        pick = min(
            pool,
            key=lambda q: (abs(q["difficulty"] - diff), abs(q["bloom"] - target), -int(q["year"]), q["id"]),
        )
    else:
        if bloom:
            # Do not spend a scarce challenge as a starter if applications remain.
            pool = [q for q in pool if q["bloom"] == 3] or [q for q in pool if q["id"] not in TASKS] or pool
            if kind in ("remedy", "skip"):
                diff = max(1, last["difficulty"] - 1)
        pick = min(pool, key=lambda q: rank(q, diff))
    return decision(pick, reason, kind)
