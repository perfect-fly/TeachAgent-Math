"""Exact substitution for a finite sum of differences of linear reciprocals."""

from fractions import Fraction
import re


TOPIC = re.compile(r"裂项|相消|抵消|首尾.{0,8}项|留下.{0,8}项|同一通项|相减的倒数")
EXTRACT = """从学生原始题面提取有限裂项求和的参数，只输出一个 JSON 对象或 null。
支持两种形式：scale × Σ 1/[a_j a_(j+k)]（product=true），或 scale × Σ(1/a_j−1/a_(j+k))（product=false）。
以原题所求的和确定 product、scale 和下标范围。后续学生提供的裂项算式仅用于了解进度。
用第一组分母确定 a_j=mj+b。题面直接给出两个一次分母 mj+b、mj+c 时，将 c 原样写入 second_intercept，shift 填 null。
题面直接用 a_(j+k) 表示第二个分母时，将 k 原样写入 shift，second_intercept 填 null。
scale 是题面给出的乘数（分子、分母），没有则为 [1,1]。前一种形式的 scale 是原分式分子，不包含裂项后的系数。
若是已知两个前缀和的等差数列，linear 填 null，partial_sums 填两个 [项数,前缀和]。否则 linear 填 [m,b]，partial_sums 填 null。
原题给出的信息必须充分。分母无法用同一个整数系数的一次式表示、原式形式不支持或看不出求和范围时输出 null。
例如 j 从 1 到 5，对 2/(3j+1)(3j+10) 求和，其中分母是两个一次式的乘积：
{"linear":[3,1],"partial_sums":null,"bounds":[1,5],"shift":null,"second_intercept":10,"scale":[2,1],"product":true}"""


def _integer(value):
    return type(value) is int and abs(value) <= 10**9


def _pair(value):
    return isinstance(value, list) and len(value) == 2 and all(_integer(item) for item in value)


def _fraction_tex(value):
    if value.denominator == 1:
        return str(value.numerator)
    sign = "-" if value < 0 else ""
    return rf"{sign}\frac{{{abs(value.numerator)}}}{{{value.denominator}}}"


def problem_text(question, history, *, earlier_student=None):
    if not TOPIC.search(question):
        return None
    earlier = [turn["content"] for turn in (history or [])[-6:]
               if turn.get("role") == "user" and isinstance(turn.get("content"), str)]
    return "\n".join([*(earlier_student or []), *earlier, question])


def substitution_steps(spec):
    fields = {"linear", "partial_sums", "bounds", "shift", "second_intercept", "scale", "product"}
    if not isinstance(spec, dict) or spec.keys() != fields:
        raise ValueError("Invalid telescoping calculation fields.")
    linear, partial_sums = spec["linear"], spec["partial_sums"]
    bounds, scale, product = (spec[key] for key in ("bounds", "scale", "product"))
    shift, second_intercept = spec["shift"], spec["second_intercept"]
    if not (_pair(bounds) and _pair(scale) and type(product) is bool):
        raise ValueError("Telescoping parameters must be bounded integers.")
    if linear is None and isinstance(partial_sums, list) and len(partial_sums) == 2 and all(map(_pair, partial_sums)):
        (u, su), (v, sv) = partial_sums
        if min(u, v) <= 0 or u == v:
            raise ValueError("Need two distinct positive prefix lengths.")
        avg_u, avg_v = Fraction(su, u), Fraction(sv, v)
        m = 2 * (avg_v - avg_u) / (v - u)
        b = avg_u - m * Fraction(u + 1, 2)
        if m.denominator != 1 or b.denominator != 1:
            raise ValueError("The denominator sequence is not integer-linear.")
        slope, intercept = int(m), int(b)
        derivation = (rf"由等差数列前缀和 \(S_n/n=m(n+1)/2+b\)，"
                      rf"代入 \(S_{{{u}}}={su}\)、\(S_{{{v}}}={sv}\)，得 \(m={slope}\)、\(b={intercept}\)。")
    elif _pair(linear) and partial_sums is None:
        slope, intercept = linear
        derivation = ""
    else:
        raise ValueError("Need an integer-linear denominator or two given prefix sums.")
    start, stop = bounds
    numerator, denominator = scale
    if not slope or not denominator or not 0 <= stop - start < 1000:
        raise ValueError("Invalid telescoping formula, factor, or range.")
    shift_explanation = ""
    if shift is None and _integer(second_intercept):
        shift, remainder = divmod(second_intercept - intercept, slope)
        if remainder:
            raise ValueError("The denominators do not differ by an integer index shift.")
        first_constant = f"({intercept})" if intercept < 0 else str(intercept)
        shift_explanation = rf"将分母常数差换算为下标偏移，得 \(k=\frac{{{second_intercept}-{first_constant}}}{{{slope}}}={shift}\)。"
    elif not _integer(shift) or second_intercept is not None:
        raise ValueError("Need an explicit index shift or the second denominator's constant term.")
    if not shift:
        raise ValueError("The index shift must be nonzero.")

    positive = set(range(start, stop + 1))
    negative = set(range(start + shift, stop + shift + 1))
    positive_remaining = sorted(positive - negative)
    negative_remaining = sorted(negative - positive)
    if len(positive_remaining) > 12:
        raise ValueError("Too many surviving terms for a step-by-step substitution.")
    values = {j: slope * j + intercept for j in positive | negative}
    if 0 in values.values():
        raise ValueError("A denominator is zero in the original sum.")

    factor = Fraction(numerator, denominator)
    if product:
        factor /= slope * shift
    total = factor * (sum(Fraction(1, values[j]) for j in positive_remaining)
                      - sum(Fraction(1, values[j]) for j in negative_remaining))
    formula = rf"a_j={slope}j{intercept:+d}"
    explanation = rf"{derivation}统一分母为 \({formula}\)。{shift_explanation}"
    if product:
        explanation += (rf"因 \(a_{{j+k}}-a_j=mk={slope * shift}\)，"
                        r"由 \(\frac{1}{a_j}-\frac{1}{a_{j+k}}=\frac{a_{j+k}-a_j}{a_ja_{j+k}}\) 拆分。")
    explanation += (rf"原和为 \({_fraction_tex(factor)}\sum_{{j={start}}}^{{{stop}}}"
                    rf"\left(\frac{{1}}{{a_j}}-\frac{{1}}{{a_{{j{shift:+d}}}}}\right)\)。")
    overlap = positive & negative
    if overlap:
        cancellation = f"共同下标从 {min(overlap)} 到 {max(overlap)}，对应项系数相反，相消。"
    else:
        cancellation = "两组下标没有交集，各项都保留。"
    positive_symbols = "+".join(rf"\frac{{1}}{{a_{{{j}}}}}" for j in positive_remaining)
    negative_symbols = "-".join(rf"\frac{{1}}{{a_{{{j}}}}}" for j in negative_remaining)
    cancellation += rf"括号内保留 \({positive_symbols}-{negative_symbols}\)。"
    terms = r",\quad ".join(
        rf"a_{{{j}}}={slope}\cdot({j}){intercept:+d}={values[j]}"
        for j in sorted(positive_remaining + negative_remaining)
    )
    positive_tex = "+".join(rf"\frac{{1}}{{{values[j]}}}" for j in positive_remaining)
    negative_tex = "+".join(rf"\frac{{1}}{{{values[j]}}}" for j in negative_remaining)
    calculation = (rf"{_fraction_tex(factor)}\left[\left({positive_tex}\right)"
                   rf"-\left({negative_tex}\right)\right]={_fraction_tex(total)}")
    return [
        {"text": explanation, "evidence_ids": []},
        {"text": cancellation, "evidence_ids": []},
        {"text": rf"按通项 \({formula}\) 逐个代入保留下标：\[{terms}.\]", "evidence_ids": []},
        {"text": rf"代入保留项，按精确分数通分并约分：\[{calculation}.\]", "evidence_ids": []},
    ]
