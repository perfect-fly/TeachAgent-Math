"""人工抽检：打印 10 条 base/RAG 回答 + judge 判定，供人工核对。"""
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from openai import OpenAI  # noqa: E402

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL  # noqa: E402

API = "http://127.0.0.1:8000"
llm = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)


def post(path, payload):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(API + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as r:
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


def judge(q, gold, ab, ar):
    prompt = f"""你是高中数学阅卷老师。题目：{q}
参考答案：{gold}
回答A：{ab}
回答B：{ar}
请分别判断回答A、B最终选择的选项（A/B/C/D/UNKNOWN），只输出 JSON：{{"A":"X","B":"Y"}}"""
    r = llm.chat.completions.create(model=DEEPSEEK_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0.0)
    txt = r.choices[0].message.content or ""
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        return json.loads(m.group(0)) if m else {"A": "UNKNOWN", "B": "UNKNOWN"}
    except Exception:  # noqa: BLE001
        return {"A": "UNKNOWN", "B": "UNKNOWN"}


def tail(s, n=120):
    return s[-n:].replace("\n", " ")


def main():
    random.seed(42)
    docs = [json.loads(line) for line in (BASE / "data" / "processed" / "documents.jsonl").open(encoding="utf-8")]
    qs = [d for d in docs if d.get("type") == "question"]
    mcq = [d for d in qs if (d.get("answer") or "").strip()[:1] in "ABCD" and len((d.get("answer") or "").strip()) <= 3]
    sample = random.sample(mcq, 10)

    def one(i_d):
        i, d = i_d
        q = d["question"][:300]
        gold = d["answer"].strip()[:1]
        ab = base_answer(q)
        ar = rag_answer(q)
        j = judge(q, gold, ab, ar)
        return i, d, q, gold, ab, ar, j

    with ThreadPoolExecutor(max_workers=5) as ex:
        rows = list(ex.map(one, enumerate(sample)))

    for i, d, q, gold, ab, ar, j in rows:
        print("=" * 60)
        print(f"[{i}] 题目：{q[:80]}")
        print(f"    参考答案：{gold}")
        print(f"    base 回答末尾：{tail(ab)}")
        print(f"    RAG  回答末尾：{tail(ar)}")
        print(f"    judge: base={j.get('A')} ({'对' if j.get('A')==gold else '错'}) | RAG={j.get('B')} ({'对' if j.get('B')==gold else '错'})")


if __name__ == "__main__":
    main()
