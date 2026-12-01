"""对放大生成的 guided_dialogues.jsonl 抽样做 GLM 质检。"""
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from openai import OpenAI  # noqa: E402

from config import GLM_API_KEY, GLM_BASE_URL, GLM_MODEL  # noqa: E402

glm = OpenAI(api_key=GLM_API_KEY, base_url=GLM_BASE_URL)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200

JUDGE = """你是高中数学教学评审。请对下面的"教师-学生引导对话"打分（1-5 分，5 最好）。
【题目】{q}
【标准答案】{gold}
【学生困惑类型】{ctype}
【对话】
{dialogues}
【最终答案】{final}

评分维度：
- guidance：教师是否用提问/提示引导，而不是直接报答案
- no_leak：是否避免过早泄露最终答案
- progress：对话是否逐步推进、学生有进步
- correctness：最终答案是否与标准答案一致
- language：中文是否自然、LaTeX 是否规范

只输出 JSON：{{"guidance":x,"no_leak":x,"progress":x,"correctness":x,"language":x}}"""


def judge_one(d):
    turns = d.get("dialogues") or []
    dialog_text = "\n".join(f"{t.get('role')}: {t.get('content','')}" for t in turns)[:3000]
    try:
        r = glm.chat.completions.create(
            model=GLM_MODEL,
            messages=[{"role": "user", "content": JUDGE.format(
                q=d.get("question", "")[:250], gold=d.get("_gold", ""), ctype=d.get("confusion_type", ""),
                dialogues=dialog_text, final=d.get("final_answer", ""))}],
            temperature=0.0,
        )
        txt = (r.choices[0].message.content or "").strip()
        m = re.search(r"\{.*\}", txt, re.S)
        return json.loads(m.group(0)) if m else None
    except Exception:  # noqa: BLE001
        return None


def main():
    rows = [json.loads(l) for l in (BASE / "data" / "sft" / "guided_dialogues.jsonl").open(encoding="utf-8")]
    gold = {}
    for line in (BASE / "data" / "processed" / "documents.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        if d.get("type") == "question":
            gold[d["id"]] = d.get("answer", "")
    for r in rows:
        r["_gold"] = gold.get(r.get("_source_id", ""), "")
    random.seed(42)
    sample = random.sample(rows, min(N, len(rows)))
    print(f"total={len(rows)}, sample={len(sample)}", flush=True)

    scores = {"guidance": [], "no_leak": [], "progress": [], "correctness": [], "language": []}
    ok = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(judge_one, r) for r in sample]
        for i, f in enumerate(as_completed(futs), 1):
            s = f.result()
            if s:
                ok += 1
                for k in scores:
                    if isinstance(s.get(k), (int, float)):
                        scores[k].append(s[k])
            if i % 50 == 0:
                print(f"  judged {i}/{len(sample)}", flush=True)

    print(f"\n=== GLM 质检（{ok} 条有评分）===", flush=True)
    if ok:
        for k, v in scores.items():
            print(f"  {k:12s} 平均={sum(v)/len(v):.2f}  (n={len(v)})", flush=True)
    out = BASE / "data" / "sft" / "guided_quality.json"
    out.write_text(json.dumps({"n": len(rows), "sample": len(sample), "scored": ok,
                               "avg": {k: (sum(v)/len(v) if v else None) for k, v in scores.items()}}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved:", out, flush=True)


if __name__ == "__main__":
    main()
