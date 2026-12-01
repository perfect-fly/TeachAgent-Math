"""生成格式对齐数据：单轮（题目, 级别）→ 格式化引导回答。

- 级别 L1 启发 / L2 提示 / L3 讲解
- 格式契约：中文 + LaTeX + 引用 [来源: ...] + L3 的最终答案行
- 输出：data/sft/format_sft.jsonl（train/val 拆分）
"""
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from openai import OpenAI  # noqa: E402

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL  # noqa: E402

SFT = BASE / "data" / "sft"
llm = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
random.seed(42)

LEVELS = ["L1", "L2", "L3"]
LEVEL_DESC = {
    "L1": "只提一个引导性问题，不给任何计算步骤和最终答案",
    "L2": "给出关键公式或下一步方向，但不给最终答案",
    "L3": "给出完整步骤和最终答案",
}

SYSTEM = (
    "你是高中数学老师，采用苏格拉底式引导。当前级别：{level}\n"
    "要求：{desc}\n"
    "数学公式用 LaTeX（行内 $...$，行间 $$...$$）；回答末尾标注来源，格式 [来源: 年份/卷别]。"
)


def gen_one(d, level):
    q = d["question"]
    ans = d.get("answer", "")
    sol = (d.get("solution") or "")[:800]
    src = f"{d.get('year', '')}/{d.get('exam', '')}" if d.get("exam") else str(d.get("year", ""))
    prompt = f"""你是高中数学老师。请针对下面这道题，生成一条【引导式回答】。

【题目】{q}
【标准答案】{ans}
【解析】{sol}

【当前级别】{level}
【要求】{LEVEL_DESC[level]}

【格式硬要求】
1. 全程中文，数学公式用 LaTeX；
2. 回答末尾单独一行写：[来源: {src}]
3. {"若是 L3，末尾再单独一行写：最终答案：" + ans if level == "L3" else "L1/L2 不要写最终答案"}

直接输出回答正文，不要 JSON、不要多余解释。"""
    for _ in range(2):
        try:
            resp = llm.chat.completions.create(
                model=DEEPSEEK_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0.6, max_tokens=1500
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception:  # noqa: BLE001
            time.sleep(1)
    return None


def main():
    docs = []
    for line in (BASE / "data" / "processed" / "documents.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        if d.get("type") != "question":
            continue
        if not (d.get("answer") or "").strip() or len((d.get("solution") or "").strip()) < 50:
            continue
        docs.append(d)
    sample = random.sample(docs, min(N, len(docs)))
    jobs = [(d, random.choice(LEVELS)) for d in sample]
    print(f"docs={len(sample)}, total={len(jobs)}", flush=True)

    results = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(gen_one, d, lv): (d, lv) for d, lv in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            d, lv = futs[f]
            try:
                resp = f.result()
            except Exception:  # noqa: BLE001
                resp = None
            if resp and len(resp) > 30:
                results.append({"messages": [
                    {"role": "system", "content": SYSTEM.format(level=lv, desc=LEVEL_DESC[lv])},
                    {"role": "user", "content": d["question"]},
                    {"role": "assistant", "content": resp},
                ], "meta": {"source_id": d["id"], "level": lv}})
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}  ({time.time() - t0:.0f}s)", flush=True)

    random.shuffle(results)
    n_val = max(1, int(len(results) * 0.1))
    val, train = results[:n_val], results[n_val:]
    for name, items in [("format_train.jsonl", train), ("format_val.jsonl", val)]:
        with (SFT / name).open("w", encoding="utf-8") as f:
            for x in items:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"完成: 有效 {len(results)}, train={len(train)}, val={len(val)}, 用时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
