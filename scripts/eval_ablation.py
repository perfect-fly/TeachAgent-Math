"""生成消融实验：Base(无RAG) vs +RAG vs +引导，测准确率/引用/sympy/延迟。

需要本地服务已启动（http://127.0.0.1:8000）。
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

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL  # noqa: E402

API = "http://127.0.0.1:8000"
N_SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 300
WORKERS = 8

llm = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)


def post(path, payload, timeout=180):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(API + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def final_option(ans: str):
    """从回答里抽最终选项 A/B/C/D。"""
    pats = [
        r"(?:正确答案|答案|故选|应选|选择|选)\s*[:：]?\s*(?:是|为)?\s*([A-D])",
        r"\b([A-D])\b",
    ]
    for p in pats:
        m = re.findall(p, ans)
        if m:
            return m[-1]
    return None


def eval_base(d):
    q = d["question"][:400]
    resp = llm.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": "请解答这道高中数学题，并给出最终选项：\n" + q}],
        temperature=0.3,
    )
    return resp.choices[0].message.content or ""


def eval_rag(d):
    r = post("/api/chat", {"query": d["question"][:400]})
    return r


def eval_guided(d):
    r = post("/api/chat/guided", {"query": d["question"][:400], "level": 3})
    return r


def main():
    random.seed(42)
    docs = [json.loads(line) for line in (BASE / "data" / "processed" / "documents.jsonl").open(encoding="utf-8")]
    qs = [d for d in docs if d.get("type") == "question"]
    mcq = [d for d in qs if (d.get("answer") or "").strip()[:1] in "ABCD" and len((d.get("answer") or "").strip()) <= 3]
    print(f"question docs={len(qs)}, MCQs={len(mcq)}", flush=True)
    sample = random.sample(mcq, min(N_SAMPLE, len(mcq)))
    print(f"sample={len(sample)}", flush=True)

    results = {"base": [], "rag": [], "guided": []}

    def run_one(mode, d):
        t0 = time.time()
        gold = d["answer"].strip()[:1]
        try:
            if mode == "base":
                ans = eval_base(d)
                cit, ver = 0, 0
            elif mode == "rag":
                r = eval_rag(d)
                ans = r.get("answer", "")
                cit = len(r.get("citations") or [])
                ver = 1 if r.get("verification") else 0
            else:
                r = eval_guided(d)
                ans = r.get("answer", "")
                cit = len(r.get("citations") or [])
                ver = 1 if r.get("verification") else 0
            pred = final_option(ans)
            ok = (pred == gold) if pred else (gold in ans)
            return {"mode": mode, "gold": gold, "pred": pred, "ok": ok, "cit": cit, "ver": ver, "lat": time.time() - t0}
        except Exception as e:  # noqa: BLE001
            return {"mode": mode, "gold": gold, "pred": None, "ok": False, "cit": 0, "ver": 0, "lat": time.time() - t0, "err": str(e)}

    for mode in ["base", "rag", "guided"]:
        print(f"===== {mode} =====", flush=True)
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(run_one, mode, d) for d in sample]
            for i, f in enumerate(as_completed(futs), 1):
                results[mode].append(f.result())
                if i % 50 == 0:
                    print(f"  {mode} {i}/{len(sample)}", flush=True)

    # 汇总
    summary = {}
    for mode in ["base", "rag", "guided"]:
        rs = results[mode]
        m = len(rs)
        acc = sum(1 for r in rs if r["ok"]) / m
        cit = sum(1 for r in rs if r["cit"]) / m
        ver = sum(1 for r in rs if r["ver"]) / m
        lat = sum(r["lat"] for r in rs) / m
        summary[mode] = {"n": m, "acc": acc, "citation": cit, "sympy": ver, "avg_lat": lat}
        print(f"[{mode}] n={m}  acc={acc:.4f}  citation={cit:.4f}  sympy={ver:.4f}  lat={lat:.2f}s", flush=True)

    out = BASE / "data" / "eval" / "ablation_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "details": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved:", out, flush=True)


if __name__ == "__main__":
    main()
