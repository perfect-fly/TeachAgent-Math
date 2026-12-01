"""用智谱 GLM 做独立 judge，公平比较 base vs RAG（严格判定：必须明确给出最终选项）。

需要 .env 里配置：
    GLM_API_KEY=...
    GLM_MODEL=glm-4-flash
"""
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from openai import OpenAI  # noqa: E402

from config import (  # noqa: E402
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    GLM_API_KEY,
    GLM_BASE_URL,
    GLM_MODEL,
)

API = "http://127.0.0.1:8000"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
WORKERS = 6

deepseek = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
glm = OpenAI(api_key=GLM_API_KEY, base_url=GLM_BASE_URL)


def post(path, payload, timeout=180):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(API + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def base_answer(q):
    r = deepseek.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": "请解答这道高中数学选择题，最后明确给出选项：\n" + q}],
        temperature=0.3,
    )
    return r.choices[0].message.content or ""


def rag_answer(q):
    return post("/api/chat", {"query": q})["answer"]


JUDGE_PROMPT = """你是严格的高中数学阅卷老师。请只根据回答中**明确写出的最终选项**判断，不要替它推断。
【题目】{q}
【参考答案】{gold}
【回答】{ans}

判断规则：
- 回答里明确写了最终选择（如"答案：B""故选B""最终答案：B"）→ 输出该字母；
- 回答里没有明确给出最终选项，只在过程中提到多个字母 → 输出 UNKNOWN；
- 只输出一个字母（A/B/C/D）或 UNKNOWN，不要任何解释。"""


def judge(q, gold, ans):
    try:
        r = glm.chat.completions.create(
            model=GLM_MODEL,
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(q=q, gold=gold, ans=ans)}],
            temperature=0.0,
        )
        txt = (r.choices[0].message.content or "").strip().upper()
        m = re.search(r"\b([A-D])\b", txt)
        if m:
            return m.group(1)
        if "UNKNOWN" in txt or "未知" in txt:
            return "UNKNOWN"
        return "UNKNOWN"
    except Exception as e:  # noqa: BLE001
        return "ERR:" + str(e)[:40]


def one(d):
    q = d["question"][:400]
    gold = d["answer"].strip()[:1]
    t0 = time.time()
    try:
        ab = base_answer(q)
        ar = rag_answer(q)
        jb = judge(q, gold, ab)
        jr = judge(q, gold, ar)
        return {"gold": gold, "judge_base": jb, "judge_rag": jr, "lat": time.time() - t0}
    except Exception as e:  # noqa: BLE001
        return {"gold": gold, "judge_base": "ERR", "judge_rag": "ERR", "err": str(e), "lat": time.time() - t0}


def main():
    if not GLM_API_KEY:
        print("ERROR: 未配置 GLM_API_KEY，请先在 .env 里填写", flush=True)
        sys.exit(1)
    random.seed(42)
    docs = [json.loads(line) for line in (BASE / "data" / "processed" / "documents.jsonl").open(encoding="utf-8")]
    qs = [d for d in docs if d.get("type") == "question"]
    mcq = [d for d in qs if (d.get("answer") or "").strip()[:1] in "ABCD" and len((d.get("answer") or "").strip()) <= 3]
    sample = random.sample(mcq, min(N, len(mcq)))
    print(f"sample={len(sample)}, judge={GLM_MODEL}", flush=True)

    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(one, d) for d in sample]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 20 == 0:
                print(f"  {i}/{len(sample)}", flush=True)

    n = len(rows)
    base_acc = sum(1 for r in rows if r["judge_base"] == r["gold"]) / n
    rag_acc = sum(1 for r in rows if r["judge_rag"] == r["gold"]) / n
    unknown_base = sum(1 for r in rows if r["judge_base"] == "UNKNOWN") / n
    unknown_rag = sum(1 for r in rows if r["judge_rag"] == "UNKNOWN") / n
    print(f"\n[GLM-as-Judge] n={n}", flush=True)
    print(f"  base 准确率 = {base_acc:.4f}  (UNKNOWN {unknown_base:.2%})", flush=True)
    print(f"  RAG  准确率 = {rag_acc:.4f}  (UNKNOWN {unknown_rag:.2%})", flush=True)
    out = BASE / "data" / "eval" / "judge_glm_results.json"
    out.write_text(json.dumps({"n": n, "judge": GLM_MODEL, "base_acc": base_acc, "rag_acc": rag_acc, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved:", out, flush=True)


if __name__ == "__main__":
    main()
