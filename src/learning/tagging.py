"""Deterministic, conservative labels. No probability is inferred from a matching score."""

import re
from collections import defaultdict

from .corpus import OPTION
from .topics import HINTS, PATTERNS

DERIV = re.compile(r"导数|求导|f\s*['′]|切线斜率")
SKIP = set(
    "对应关系 实际问题 数据分析与决策 一般式 函数值 解析式法 实际测量问题 函数应用问题 函数模型 线性运算 一元二次函数 范围问题 最值问题 数学活动 分析问题 提出问题 典型问题 充分条件 必要条件".split()
)
ALIAS = {
    "数列求通项": "通项公式|求.*?通项",
    "直线斜率": "直线.{0,50}斜率",
    "裂项相消法": "裂项",
    "正弦定理": "正弦定理",
    "指数函数性质": "指数函数",
    "对数运算性质": "对数运算|对数性质",
    "正态分布": "正态分布",
    "复数的代数形式": "复数|虚数单位",
    "平面法向量": "法向量",
    "三角形面积公式": "三角形.{0,30}面积",
    "二倍角公式": "倍角",
    "直线与椭圆的位置关系": "直线.{0,30}椭圆",
    "椭圆的几何性质": "椭圆",
    "双曲线的几何性质": "双曲线",
    "抛物线的几何性质": "抛物线",
    "不等式性质": "不等式",
    "数列的概念": "数列",
    "向量的概念": "向量",
    "等差数列公差": "公差",
    "等比数列公比": "公比",
    "简单三角恒等变换": r"\\(?:sin|cos|tan)\b",
    "对数的概念": r"\\(?:log|ln)\b",
    "概率的基本性质": "概率",
    "函数的概念": "函数",
    "集合的概念": "集合",
}
BLOOM = ["记忆", "理解", "应用", "分析", "评价", "创造"]


def metadata(q):
    t = q["question"]
    if re.search("设计.{0,15}方案|构造一个|编制|编写.*程序", t):
        b = 6
    elif re.search("评价|是否合理|判断.*?理由|指出.*?错误", t):
        b = 5
    elif re.search("证明|求证|讨论|是否存在|取值范围|恒成立", t) or len(q["answers"]) > 1:
        b = 4
    elif re.search("含义|表示的意义|解释|描述", t):
        b = 2
    elif re.search("写出.{0,10}(定义|公式)|称为|叫什么", t):
        b = 1
    else:
        b = 3
    difficulty = min(
        5,
        1
        + int(len(q["solution"]) > 120)
        + int(len(q["solution"]) > 420)
        + int(len(q["solution"]) > 950)
        + int(b >= 4)
        + int(len(q["answers"]) >= 3),
    )
    return {
        "question_id": q["id"],
        "bloom": b,
        "bloom_name": BLOOM[b - 1],
        "difficulty": difficulty,
        "method": "heuristic-v1",
    }


class Tagger:
    def __init__(self, nodes):
        self.names = defaultdict(list)
        for n in nodes:
            if n["type"] == "kp":
                self.names[n["name"]].append(n)
        self.alias = {n: re.compile(pattern) for n, pattern in ALIAS.items()}
        self.keywords = re.compile(
            "|".join(
                re.escape(x)
                for x in sorted(self.names, key=lambda x: (-len(x), x))
                if len(x) >= 3 and x not in SKIP
            )
        )

    def classify(self, q):
        stem = OPTION.split(q["question"], maxsplit=1)[0].replace("\n", " ")
        solution = q["solution"][:900]
        scores = {}
        evidence = {}

        def record(name, score, proof):
            if name in self.names and score > scores.get(name, 0):
                scores[name] = score
                evidence[name] = proof[:60]

        # Prefer the requested operation to incidental facts given in the stem.
        for name, pattern in [
            ("充要条件", r"甲[：:].*乙[：:]|是.{1,60}的[（(]\s*[)）]"),
            ("条件概率", r"(?:若|已知)该.*?则该.*?概率"),
            ("二项展开式通项", r"展开式.*(?:常数项|的系数)"),
            ("向量数量积", r"夹角.{0,120}(?:则|那么).{0,8}\|"),
            ("等差数列前 n 项和公式", r"等差数列.*?前.{1,20}项.*?(?:和|分别为)"),
            ("等比数列前 n 项和公式", r"等比数列.*?前.{1,20}项.*?(?:和|分别为)"),
            ("轨迹问题", "轨迹"),
            ("命题", r"(?:正确|错误)命题的序号"),
            ("复数乘法", r"复数.*?\)\s*(?:\^|\()"),
        ]:
            m = re.search(pattern, stem)
            if m and (name != "充要条件" or re.search("充分|必要|充要", q["question"])):
                record(name, 145, m[0])
        for name, pattern in PATTERNS.items():
            m = pattern.search(stem)
            if not m:
                continue
            if name == "用导数研究函数单调性" and not DERIV.search(stem + solution):
                continue
            if name == "函数单调性" and DERIV.search(stem + solution):
                continue
            if name == "排列组合综合问题" and "概率" in stem:
                continue
            if name == "平均数" and "方差" in stem:
                continue
            if name == "直线与圆的位置关系" and "椭圆" in stem:
                continue
            if (
                name == "导数的几何意义"
                and re.search("椭圆|双曲线|抛物线|圆心", stem)
                and not DERIV.search(solution)
            ):
                continue
            if name == "复数的模" and not re.search(r"虚数|复数|mathrm\{i\}", stem):
                continue
            if name in ("等差数列通项公式", "等比数列通项公式") and "项和" in stem:
                continue
            if name == "周期性" and not re.search(r"sin|cos|tan|三角", stem):
                continue
            value = (
                120
                if name
                in (
                    "等差数列前 n 项和公式",
                    "等比数列前 n 项和公式",
                    "向量垂直条件",
                    "向量夹角",
                    "二项式系数",
                    "共轭复数",
                    "复数的模",
                    "条件概率",
                    "随机变量均值",
                    "充要条件",
                    "用导数研究函数单调性",
                    "函数极值",
                )
                else 100
            )
            if name in ("交集", "并集", "补集"):
                value = 105 if len(set(re.findall(r"\\cap\b|\\cup\b|补集", stem))) == 1 else 86
            if name == "古典概型概率计算" and not re.search("等可能|古典|随机|任取|抽取", stem):
                continue
            if name == "古典概型概率计算" and re.search(r"概率(?:为|是|等于)?\s*[（(]", stem):
                value = 130
            record(name, value, m[0])
        for text, weight in [(stem, 60), (solution, 33)]:
            for m in self.keywords.finditer(text):
                record(m[0], weight + min(len(m[0]), 12), m[0])
            for label, pattern in self.alias.items():
                m = pattern.search(text)
                if m:
                    record(label, weight - 12, m[0])
        labels = []
        for name in sorted(scores, key=lambda a: -scores[a]):
            choices = self.names[name]
            high = [n for n in choices if n["stage"] == "高中"]
            pool = high or choices
            if len(pool) > 1:
                if name in ("函数最大值", "函数最小值"):
                    pool = [n for n in pool if ("导数" in n["block"]) == bool(DERIV.search(stem + solution))]
                elif name == "弦长问题":
                    pool = [
                        n
                        for n in pool
                        if (n["block"] == "圆锥曲线") == bool(re.search("椭圆|抛物线|双曲线", stem))
                    ]
                else:
                    continue
            if not pool:
                continue
            n = pool[0]
            if any(x["name"] in name or name in x["name"] for x in labels):
                continue
            labels.append(
                dict(
                    kp_id=n["id"],
                    name=name,
                    role="secondary" if labels else "primary",
                    evidence=evidence[name],
                    score=scores[name],
                )
            )
            if len(labels) == 3:
                break
        # Only unambiguous, text-only, single-choice items enter the scored practice pool.
        auto = bool(
            labels
            and labels[0]["score"] >= 100
            and q["choice"]
            and not q["flags"]
            and labels[0]["name"] in HINTS
            and len(q["question"]) < 680
            and len(q["solution"]) < 1900
            and not re.search(
                r"图|表中|图形|下表|[（(]E[）)]|E[.．、]|\\begin\{tikz|以下说法|选项中错误|有误|不存在正确|原答案",
                q["question"],
            )
            and not re.search(r"矛盾|有误|均不|选项不符|无正确|无解答|题意不清|勘误", q["solution"])
        )
        if auto and (
            labels[0]["name"] not in HINTS
            or re.search(r"封闭|①|交点到|的两个实根|最多为|\\cdots.*\\cdots", stem)
        ):
            auto = False
        if (
            auto
            and len(labels) > 1
            and labels[1]["score"] >= 100
            and labels[0]["score"] == labels[1]["score"]
        ):
            auto = False
        # Never apply discrete-probability or 2D-distance feedback to another domain.
        if auto:
            name = labels[0]["name"]
            guards = {
                "古典概型概率计算": "区间|面积|区域|连续|均匀分布|圆内|线段上",
                "点到直线距离公式": "平面|空间|棱锥",
                "定义域": "定义域为.{1,36}(?:任意|满足|若|则)|的解集",
                "复数除法": "旋转|辐角|共轭|的模|取值范围|[|]",
                "交集": "个数|多少|子集",
                "并集": "子集|多少",
                "等差数列通项公式": "概率|选法|方案",
                "等比数列通项公式": "概率|选法|方案",
            }
            if name in guards and re.search(guards[name], stem):
                auto = False
        return {
            "question_id": q["id"],
            "labels": labels,
            "status": "candidate" if labels else "unmatched",
            "practice": auto,
            "method": "offline-rules-v1",
        }
