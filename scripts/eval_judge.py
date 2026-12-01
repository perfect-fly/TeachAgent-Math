"""用 LLM-as-Judge 公平比较 base vs RAG（排除正则抽选项的偏差）。"""
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from openai import OpenAI  # noqa: E402

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL  # noqa: E402

API = "http://127.0.0.1:8000"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
WORKERS = 8
llm = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)


def post(path, payload, timeout=180):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(API + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def base_answer(q):
    r = llm.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": "请解答这道高中数学选择题，最后明确给出选项：\n" + q}],
        temperature=0.3,
    )
    return r.choices[0].message.content or ""


def rag_answer(q):
    return post("/api/chat", {"query": q})["answer"]


def judge(q, gold, a_base, a_rag):
    prompt = f"""你是高中数学阅卷老师。下面是一道选择题、参考答案、两个模型回答。
【题目】{q}
【参考答案】{gold}
【回答A】{a_base}
【回答B】{a_rag}
请分别判断回答A和回答B最终选择的选项（只能是 A/B/C/D/UNKNOWN），只输出 JSON：
{{"A":"X","B":"Y"}}"""
    r = llm.chat.completions.create(
        model=DEEPSEEK_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0.0
    )
    txt = r.choices[0].message.content or ""
    import re
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return {"A": "UNKNOWN", "B": "UNKNOWN"}
    try:
        return json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return {"A": "UNKNOWN", "B": "UNKNOWN"}


def main():
    random.seed(42)
    docs = [json.loads(line) for line in (BASE / "data" / "processed" / "documents.jsonl").open(encoding="utf-8")]
    qs = [d for d in docs if d.get("type") == "question"]
    mcq = [d for d in qs if (d.get("answer") or "").strip()[:1] in "ABCD" and len((d.get("answer") or "").strip()) <= 3]
    sample = random.sample(mcq, min(N, len(mcq)))
    print(f"sample={len(sample)}", flush=True)

    def one(d):
        q = d["question"][:400]
        gold = d["answer"].strip()[:1]
        t0 = time.time()
        try:
            ab = base_answer(q)
            ar = rag_answer(q)
            j = judge(q, gold, ab, ar)
            return {"gold": gold, "judge_base": j.get("A"), "judge_rag": j.get("B"), "lat": time.time() - t0}
        except Exception as e:  # noqa: BLE001
            return {"gold": gold, "judge_base": "ERR", "judge_rag": "ERR", "err": str(e), "lat": time.time() - t0}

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
    print(f"\n[LLM-as-Judge] n={n}", flush=True)
    print(f"  base 准确率 = {base_acc:.4f}", flush=True)
    print(f"  RAG  准确率 = {rag_acc:.4f}", flush=True)
    out = BASE / "data" / "eval" / "judge_results.json"
    out.write_text(json.dumps({"n": n, "base_acc": base_acc, "rag_acc": rag_acc, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved:", out, flush=True)


if __name__ == "__main__":
    main()
