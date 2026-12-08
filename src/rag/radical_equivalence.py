"""Exact checks for direct comparisons of numeric square roots."""

import re
from fractions import Fraction
from itertools import pairwise


TEX_MARKUP = re.compile(r"\\(?:left|right)(?![A-Za-z])|\\[()\[\]]|\$")
TEX_FRACTION = re.compile(r"\\(?:frac|dfrac|tfrac)\s*\{\s*(√\s*\{\s*\d+\s*\}|\d+)\s*\}\s*\{\s*(\d+)\s*\}")
RADICAL = re.compile(
    r"(?<![\dA-Za-z.}])(?P<sign>[-−]?)\s*√\s*"
    r"(?:[({]\s*(?P<numerator>\d+)(?:\s*/\s*(?P<inner_divisor>\d+))?\s*[)}]|(?P<integer>\d+))"
    r"(?:\s*/\s*(?P<outer_divisor>\d+))?(?![\d.])"
)
EXACT_RELATION = re.compile(r"=|\\neq?|≠|!=")
VERBAL_RELATION = re.compile(
    r"(?:[，。,]\s*(?:但|然而)(?:此结果|该结果|此值|该值|此)?(?:仍)?)?"
    r"(?:与|和|跟)(?:(?:参考解析|解析|资料)中(?:给出的)?)?"
)
VERBAL_INEQUALITY = re.compile(r"(?:的(?:值|结果))?\s*(?:并?不(?:符|相等|等价|一致|匹配)|不同)")
BEFORE_OPERATOR = re.compile(r"[\d}.)+\-−×*/÷^]\s*$")
AFTER_OPERATOR = re.compile(r"\s*[+\-−×*/÷^]")


def _signed_square(term):
    root = int(term["numerator"] or term["integer"])
    divisor = int(term["inner_divisor"] or 1) * int(term["outer_divisor"] or 1) ** 2
    if divisor == 0:
        return None
    return (-1 if term["sign"] else 1) * Fraction(root, divisor)


def radical_comparison_issue(steps):
    for step in steps:
        for line in step["text"].splitlines():
            math = TEX_MARKUP.sub("", line).replace(r"\sqrt", "√")
            math = TEX_FRACTION.sub(r"\1/\2", math)
            for left, right in pairwise(RADICAL.finditer(math)):
                if BEFORE_OPERATOR.search(math[:left.start()]) or AFTER_OPERATOR.match(math, right.end()):
                    continue
                relation = math[left.end():right.start()].strip()
                if EXACT_RELATION.fullmatch(relation):
                    asserts_equal = relation == "="
                elif VERBAL_RELATION.fullmatch(relation) and VERBAL_INEQUALITY.match(math[right.end():]):
                    asserts_equal = False
                else:
                    continue
                values = _signed_square(left), _signed_square(right)
                if None not in values and asserts_equal != (values[0] == values[1]):
                    actual = "相等" if values[0] == values[1] else "不相等"
                    return f"根式 {left[0].strip()} 和 {right[0].strip()} 按符号及平方精确核对后{actual}。"
    return ""


def radical_comparison_retry(issue):
    return ("\n上次写出了与精确核对不一致的根式比较。" + issue
            + "从首次出现这两个根式的步骤开始改正，直接用有理化或符号与平方得到正确关系。"
              "保留每个分项正确的推导和对应证据 ID，最终用分项已得数值计算，仍按原 JSON 字段输出。")
