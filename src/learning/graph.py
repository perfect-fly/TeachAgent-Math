"""Build a typed curriculum without merging homonyms across stages or blocks."""

import re
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
from itertools import pairwise

from .corpus import digest
from .topics import HINTS

# Curriculum judgments, not inferred from proximity. J marks junior concepts.
CHAINS = """
J实数的概念>复数的概念>复数的代数形式>共轭复数>复数除法
复数的代数形式>复数的模
复数的代数形式>复数乘法>复数除法
复数的代数形式>实部
复数的代数形式>虚部
J函数的概念>函数的概念>定义域>函数单调性>单调区间
函数的概念>值域
定义域>函数奇偶性>奇函数
函数奇偶性>偶函数
函数的概念>函数零点>零点存在性定理思想
J二次函数图象>二次函数图象>二次函数零点
J一元二次方程根的判别式>判别式>一元二次不等式解法
一元二次不等式>一元二次不等式解法>含参数二次不等式
集合的概念>元素与集合的关系>子集>真子集
集合的概念>并集
集合的概念>交集
集合的概念>补集
命题>充分条件>充要条件
命题>必要条件>充要条件
数列的概念>等差数列>等差数列公差>等差数列通项公式>等差数列前 n 项和公式
数列的概念>等比数列>等比数列公比>等比数列通项公式>等比数列前 n 项和公式
数列前 n 项和>裂项相消法
等比数列前 n 项和公式>错位相减法
平均变化率>瞬时变化率>导数的概念>导数的几何意义>切线斜率
导数的概念>导数四则运算法则>简单复合函数求导
导数的概念>用导数研究函数单调性>导数与不等式
函数单调性>用导数研究函数单调性>导数与函数零点
函数零点>导数与函数零点
导数的概念>幂函数导数
J平面直角坐标系>直线斜率>直线方程点斜式
直线方程一般式>点到直线距离公式>两平行线间距离
圆的标准方程>直线与圆的位置关系
J勾股定理>两点间距离公式>圆的标准方程
椭圆的定义>椭圆的焦点>椭圆的离心率
双曲线的定义>双曲线的焦点>双曲线的离心率
双曲线的标准方程>双曲线的渐近线
抛物线的定义>抛物线的焦点
抛物线的定义>抛物线的准线
向量的概念>向量的模>向量数量积>向量垂直条件
向量的概念>向量夹角>向量数量积
向量的概念>向量坐标表示>向量坐标运算
J平均数>平均数>方差>标准差
J方差>方差
J简单事件概率>概率>条件概率>条件概率公式>全概率公式
样本空间>古典概型>古典概型概率计算
随机事件>事件运算>条件概率
离散型随机变量>随机变量分布列>随机变量均值>随机变量方差
组合数>二项式定理>二项展开式通项
二项式定理>二项式系数
排列>排列组合综合问题
组合>排列组合综合问题
任意角三角函数定义>正弦函数>正弦函数图象
任意角三角函数定义>余弦函数>余弦函数图象
对数的概念>对数运算性质>换底公式
对数的概念>对数函数>对数函数性质
"""
JUNIOR_VOLUMES = {
    "七上": "数与式 方程与方程组 几何基础",
    "七下": "几何基础 数与式 函数 方程与方程组 不等式与不等式组 统计与概率",
    "八上": "三角形 图形变换 数与式",
    "八下": "数与式 三角形 四边形 函数 统计与概率",
    "九上": "方程与方程组 函数 图形变换 圆 统计与概率",
    "九下": "函数 相似 锐角三角函数、投影与视图",
}
BRIDGE_BLOCKS = {
    "数的扩展": ("数与式", "复数"),
    "式的扩展": ("数与式", "指数函数与对数函数 三角函数 一元函数导数及其应用"),
    "方程的扩展": ("方程与方程组", "函数概念与性质 一元函数导数及其应用"),
    "函数的扩展": ("函数", "函数概念与性质 指数函数与对数函数 三角函数 数列 一元函数导数及其应用"),
    "几何的扩展": ("几何基础 三角形", "立体几何初步 直线和圆的方程 平面向量及其应用"),
    "概率统计的扩展": ("统计与概率", "统计 概率 随机变量及其分布 成对数据的统计分析"),
}


def graph(raw):
    nodes, edges = [], []
    blocks, lookup = {}, defaultdict(list)

    def node(kind, stage, name, source, block="", **kwargs):
        uid = kind + "-" + digest("|".join([stage, block, name]))[:16]
        nodes.append(dict(id=uid, type=kind, stage=stage, block=block, name=name, source=source, **kwargs))
        return uid

    def link(a, b, kind, evidence):
        edges.append(dict(src=a, dst=b, type=kind, evidence=evidence))

    for code, stage in [("junior", "初中"), ("senior", "高中")]:
        sid = node("stage", stage, stage, code)
        for b in raw[code + "Points"]:
            name = b["t"]
            src = f"math-atlas/{code}Points/{name}"
            bid = blocks[stage, name] = node("block", stage, name, src)
            link(bid, sid, "part_of", src)
            for x in b["items"]:
                role = (
                    "method"
                    if re.search("法$|思想", x)
                    else (
                        "skill" if re.search("运算|计算|求|证明|应用|化简|判定|解法|互化", x) else "concept"
                    )
                )
                kid = node("kp", stage, x, src, name, role=role, practice=stage == "高中" and x in HINTS)
                lookup[("J" if code == "junior" else "") + x].append(kid)
                link(kid, bid, "part_of", src)
        for v in raw[code + "Volumes"]:
            src = f"math-atlas/{v['tag']}"
            vid = node(
                "volume",
                stage,
                v["name"],
                src,
                tag=v["tag"],
                main=v["main"],
                focus=v["focus"],
                ability=v["ability"],
            )
            link(vid, sid, "part_of", src)
            titles = (
                JUNIOR_VOLUMES[v["tag"]].split()
                if code == "junior"
                else [
                    {"函数的概念与性质": "函数概念与性质", "圆锥曲线的方程": "圆锥曲线"}.get(t, t)
                    for t in v["main"]
                ]
            )
            for title in titles:
                link(blocks[stage, title], vid, "appears_in", src + "/main 主题对照")
    for bridge in raw["bridges"]:
        title = bridge["h"]
        src = "math-atlas/衔接/" + title
        uid = node("bridge", "衔接", title, src, note=bridge["note"], steps=bridge["nodes"])
        for stage, names in zip(["初中", "高中"], BRIDGE_BLOCKS[title], strict=True):
            for b in names.split():
                link(uid, blocks[stage, b], "related_to", src)
    for line in CHAINS.strip().splitlines():
        chain = line.split(">")
        for a, b in pairwise(chain):
            if len(lookup[a]) != 1 or len(lookup[b]) != 1:
                raise ValueError((a, b))
            link(lookup[a][0], lookup[b][0], "prerequisite", "课程规则，待教师复核 · " + a + " → " + b)
    edges = list({(e["src"], e["dst"], e["type"]): e for e in edges}.values())
    ids = {n["id"] for n in nodes}
    if len(ids) != len(nodes) or any(e[k] not in ids for e in edges for k in ("src", "dst")):
        raise ValueError("节点重复或悬空边")
    for kind in ["part_of", "prerequisite"]:
        dag = TopologicalSorter()
        for e in edges:
            if e["type"] == kind:
                dag.add(e["dst"], e["src"])
        tuple(dag.static_order())
    count = Counter(n["name"] for n in nodes if n["type"] == "kp")
    return (
        nodes,
        edges,
        dict(
            types=Counter(n["type"] for n in nodes),
            stages=Counter(n["stage"] for n in nodes if n["type"] == "kp"),
            duplicate_names={k: v for k, v in count.items() if v > 1},
            empty=sum(not n["name"].strip() for n in nodes),
            relations=Counter(e["type"] for e in edges),
            dag=["part_of", "prerequisite"],
        ),
    )
