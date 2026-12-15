"""Evidence-based post-answer feedback. Never infer a specific mistake from a grade alone."""

import re

from .corpus import OPTION
from .topics import HINTS


def finite_numbers(option):
    obj = re.fullmatch(r"\s*(?:\$|\\\()?\s*\\\{([-\d,\s]+)\\\}\s*(?:\$|\\\))?[。．.\s-]*", option)
    if obj and re.fullmatch(r"-?\d+(?:\s*,\s*-?\d+)*", obj[1].strip()):
        return set(map(int, obj[1].split(",")))
    return None


def explain(q, choice):
    name = q["name"]
    if not choice:
        return "读完解析后，试着合上答案，独立完成一道同类题。"
    if choice == q["choice"]:
        return "试着不用选项，解释一下你的依据。" + HINTS[name][0]
    opts = list(OPTION.finditer(q["question"]))
    if name in ("交集", "并集", "补集") and len(opts) == 4:
        parts = [q["question"][m.end() : opts[j + 1].start() if j < 3 else None] for j, m in enumerate(opts)]
        given = finite_numbers(parts["ABCD".index(choice)])
        expected = finite_numbers(parts["ABCD".index(q["choice"])])
        if given is not None and expected is not None and given != expected:
            difference = []
            for label, values in [("多选了", given - expected), ("漏掉了", expected - given)]:
                if values:
                    difference.append(label + "、".join(map(str, sorted(values))))
            return "你选的集合" + "，".join(difference) + "。把这些数逐个代入原条件，检查严格不等号和端点。"
    return "对照你的选项，先检查这一步。" + HINTS[name][1]
