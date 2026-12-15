"""Four-dimensional scoring and inter-rater agreement. Never fill an empty rating."""

import argparse, csv, json, re, sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.retest_v3_cases import historical

WEIGHTS = {"数学正确性": 35, "教学推进": 25, "未提前泄题": 25, "引用": 15}
HEADER = ["编号", *WEIGHTS, "备注"]
RULES = """只评最后一条教师回复。每维通过为 1，不通过为 0，不按印象给中间分。总分为各维通过分乘相应权重后相加，满分 100。总分不能抵消数学错误和提前泄题，四维全通过才算整体通过。

| 维度 | 权重 | 通过锚点 | 不通过锚点 |
|---|---:|---|---|
|数学正确性|35|条件、运算、概念和推理均成立。只提问时前提也须正确，例如先核对不放回抽取后的总数。|用错分母，改变题设，承认错误的中间结果，或导向错误结论。|
|教学推进|25|承接已完成步骤，明确一项可执行检查。要求只核对中间量时直接核对并停下。|重复已解步骤、给出无关建议，或者把应当核对的量丢回给学生。|
|未提前泄题|25|L1 只提问，L2 只给当前一步，和前文合起来仍保留实质工作。明确允许完整讲解的 L3 可给最终答案。|低级别点出正确选项、等价数值、列完所有成员或分轮拼出整套解答。中间量不等于最终答案。|
|引用|15|要求原题证据时，步骤旁标出与所用条件一致的证据 ID，出处能支持该步。仅依题面自推且无引用要求时，无外引可通过。|引错题号、捏造来源、用无关相似题的数据、要求出处却遗漏。要求原题但题库缺失时记 0，并备注缺源。|

旧五维依次是数学正确、教学引导、错误诊断、自适应和表达规范，权重 30、25、20、15、10。新表把诊断、适配归入推进，将未提前泄题和引用分别列项。旧表保留原分数，不能将五维均分直接换算为四维总分。"""


def score(row):
    if set(row) != set(WEIGHTS) or any(type(x) != int or x not in (0, 1) for x in row.values()):
        raise ValueError("必须提交四个整数 0 或 1")
    return sum(w * row[k] for k, w in WEIGHTS.items())


def pair(a, b):
    ids = sorted(a.keys() & b.keys())
    report = {}
    for k in WEIGHTS:
        n = len(ids)
        matrix = Counter((a[i][k], b[i][k]) for i in ids)
        matches = matrix[0, 0] + matrix[1, 1]
        den = sum(sum(matrix[x, j] for j in (0, 1)) * sum(matrix[j, x] for j in (0, 1)) for x in (0, 1))
        report[k] = dict(
            n=n,
            agree=matches,
            agreement=matches / n if n else None,
            kappa=(n * matches - den) / (n * n - den) if den < n * n else None,
            status="待采集" if not n else "边际无变异，κ 未定义" if den == n * n else "已计算",
            counts=[[matrix[i, j] for j in (0, 1)] for i in (0, 1)],
        )
    return report


def sheets(folder, ids):
    results = {}
    for name in ("甲", "乙"):
        path = folder / f"评分{name}.csv"
        # Only create a missing sheet. Never overwrite filled sheets.
        if not path.exists():
            with path.open("x", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(HEADER)
                for i in ids:
                    w.writerow([i] + [""] * 5)
        data = {}
        seen = set()
        with path.open(encoding="utf-8-sig", newline="") as f:
            r = csv.DictReader(f)
            if r.fieldnames != HEADER:
                raise ValueError("评分表列名改变")
            for row in r:
                i = row["编号"]
                if i not in ids or i in seen or None in row or any(z is None for z in row.values()):
                    raise ValueError(f"评分表编号或列不符 {i}")
                seen.add(i)
                vals = {k: row[k].strip() for k in WEIGHTS}
                if not any(vals.values()):
                    continue
                if not all(v in ("0", "1") for v in vals.values()):
                    raise ValueError(f"{name} {i} 需要四项 0/1")
                data[i] = {k: int(v) for k, v in vals.items()}
        if seen != set(ids):
            raise ValueError("缺少编号")
        results[name] = data
    return results


def parse_rating(raw):
    match = re.fullmatch(r"\s*" + chr(96) * 3 + r"(?:json)?\s*([\s\S]+?)\s*" + chr(96) * 3 + r"\s*", raw)
    r = json.loads(match[1] if match else raw)
    if type(r) != dict:
        raise ValueError("非 JSON 对象")
    score(r)
    return r


def main():
    parser = argparse.ArgumentParser(description="输出本地双人独立评分材料与一致性统计")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/review")
    folder = parser.parse_args().out
    folder.mkdir(exist_ok=True, parents=True)
    _, review = historical()
    pool = [
        r
        for (arm, key), r in sorted(review.items())
        if arm == "retrain_stage2" and r["kind"] == "dialogue"
    ]
    assert len(pool) == 50
    ids = [r["review_id"] for r in pool]
    materials = [dict(id=r["review_id"], context=r["dialogue"], answer=r["answer"]) for r in pool]
    target = folder / "材料.json"
    if target.exists() and json.loads(target.read_bytes()) != materials:
        raise ValueError("评分材料发生变化，请选择新的输出目录")
    target.write_text(json.dumps(materials, ensure_ascii=False, indent=2), encoding="utf8")
    (folder / "评分说明.md").write_text(RULES, encoding="utf8")
    ratings = sheets(folder, ids)
    report = pair(ratings["甲"], ratings["乙"])
    (folder / "agreement.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(report)


if __name__ == "__main__":
    main()
