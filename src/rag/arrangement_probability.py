"""Exact probability checks for choosing one specified uniform work assignment."""

import re
from dataclasses import dataclass
from fractions import Fraction
from math import comb, prod


VOLUNTEER_COUNTS = re.compile(
    r"([0-9]+)\s*名志愿者\s*(?:完成|承担)\s*([0-9]+)\s*项工作"
)
NONEMPTY_VOLUNTEERS = re.compile(r"每人至少(?:完成|承担)\s*[1一]\s*项")
ONE_PERSON_PER_TASK = re.compile(r"每项(?:工作)?由\s*[1一]\s*人(?:完成|承担)")
VOLUNTEER_TOPIC = re.compile(r"志愿者|合法(?:工作)?安排")
MATCH_TOPIC = re.compile(r"乒乓球|终局序列")
WIN_TARGET = re.compile(r"先赢\s*(?:\\\(|\$)?\s*([0-9]+)\s*(?:\\\)|\$)?\s*局")
GATE_PROBABILITY = re.compile(r"过关(?:的)?概率|P\s*\(\s*A\s*\)\s*=")
NUMBER_PRODUCT = r"[0-9]+(?:[ \t]*(?:\\times|\\cdot|×|·|\*)[ \t]*[0-9]+)*"
FRACTIONS = re.compile(
    rf"\\(?:frac|dfrac|tfrac)\s*(?:\{{({NUMBER_PRODUCT})\}}|([0-9]))"
    rf"\s*(?:\{{({NUMBER_PRODUCT})\}}|([0-9]))"
    r"|(?<![0-9./])([0-9]+)[ \t]*/[ \t]*([0-9]+)(?![0-9./])"
)


@dataclass(frozen=True)
class ArrangementCheck:
    arrangements: int
    sequences: int | None

    @property
    def probability(self):
        return Fraction(1, self.arrangements)


def arrangement_check(question, requested):
    """Derive the sample-space size from the selected packet problem."""
    if ("志愿者" not in question or "指定" not in question or "选" not in question
            or not re.search(r"等概率|等可能|均匀", question)):
        return None
    volunteer = [entry.problem for entry in requested if VOLUNTEER_COUNTS.search(entry.problem)
                 and NONEMPTY_VOLUNTEERS.search(entry.problem) and ONE_PERSON_PER_TASK.search(entry.problem)]
    if len(volunteer) != 1:
        return None
    people, tasks = map(int, VOLUNTEER_COUNTS.search(volunteer[0]).groups())
    if not 1 <= people <= tasks <= 50:
        return None
    # Exclude assignments that leave at least one person without work.
    arrangements = sum((-1) ** excluded * comb(people, excluded) * (people - excluded) ** tasks
                       for excluded in range(people + 1))
    matches = [int(target[1]) for entry in requested if "乒乓球" in entry.problem
               and (target := WIN_TARGET.search(entry.problem))]
    sequences = None
    if "二元组" in question and "独立" in question and len(matches) == 1 and 1 <= matches[0] <= 20:
        wins, = matches
        sequences = 2 * sum(comb(wins - 1 + losses, losses) for losses in range(wins))
    return ArrangementCheck(arrangements, sequences)


def _fractions(text):
    result = []
    for match in FRACTIONS.finditer(text):
        numerator = match[1] or match[2] or match[5]
        denominator = match[3] or match[4] or match[6]
        divisor = prod(map(int, re.findall(r"[0-9]+", denominator)))
        if divisor:
            result.append(Fraction(prod(map(int, re.findall(r"[0-9]+", numerator))), divisor))
    return result


def _gate_probability(steps):
    for step in steps:
        for clause in re.split(r"[。；;，,\r\n]", step["text"]):
            marker = GATE_PROBABILITY.search(clause)
            if marker and (values := _fractions(clause[marker.end():])):
                return values[-1]
    return None


def arrangement_probability_issue(steps, check):
    if check is None:
        return ""
    expected = check.probability
    text = "\n".join(step["text"] for step in steps)
    for step in steps:
        source = step["text"]
        if not VOLUNTEER_TOPIC.search(source) or MATCH_TOPIC.search(source):
            continue
        for clause in re.split(r"[。；;\r\n]", source):
            if "指定" in clause and "概率" in clause:
                values = _fractions(clause.rsplit("概率", 1)[-1])
                if values and values[-1] != expected:
                    return f"志愿者分项给出的概率 {values[-1]} 与指定一个安排的概率 {expected} 不一致。"
    if expected not in _fractions(text):
        return f"答复没有明确用到选中指定志愿者安排的概率 {expected}。"

    gate = _gate_probability(steps)
    if check.sequences is not None and gate is not None:
        expected_total = gate * expected / check.sequences
        final_values = _fractions(steps[-1]["text"])
        if final_values and final_values[-1] != expected_total:
            return f"以答复给出的过关概率 {gate} 合成应得 {expected_total}，答复最后写成了 {final_values[-1]}。"
    return ""


def arrangement_probability_retry(issue, check):
    return ("\n上次指定志愿者安排的概率核对未通过。"
            + issue
            + f"资料中的全部合法安排有 {check.arrangements} 种。题目指定的是一个完整工作安排，"
              f"等概率选中它的概率为 {check.probability}。"
              "请写明这个分量，再按题目的条件和独立性重算指定二元组的概率与最终结果。"
              "保留四条加权路径和各资料编号，仍按原 JSON 字段输出。")
