"""引用指标 + 延迟拆分评测。

- Citation Precision / Recall / F1（回答里的 [来源: ...] vs 检索到的 citations）
- 无引用率、平均引用数
- 检索延迟 / 生成延迟 / 总延迟
输出：data/eval/citation_latency.json
"""
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

API = os.getenv("API_BASE", "http://127.0.0.1:8000")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
random.seed(42)


def post(path, payload, timeout=60):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last = None
    for attempt in range(2):
        req = Request(API + path, data=data, headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urlopen(req, timeout=timeout) as r:
                body = json.loads(r.read().decode("utf-8"))
            return body, time.time() - t0
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1)
    raise last


def extract_cited(ans):
    """抽取引用标签，并按 ；; 拆成独立来源（模型常合并多个来源）。"""
    labels = re.findall(r"\[来源[:：]\s*([^\]]+)\]", ans)
    parts = []
    for lab in labels:
        for p in re.split(r"[；;]", lab):
            p = p.strip()
            if p:
                parts.append(p)
    return parts


def match(part, sources):
    """把引用标签匹配到检索源（token 命中数最多者）。"""
    part = re.sub(r"^(知识点|来源)[:：]\s*", "", part.strip())
    for s in sources:
        if part and part in s:
            return s
    tokens = [t for t in re.split(r"[/、，,\s（）()\[\]——\-：:]+", part) if len(t) >= 2]
    if not tokens:
        return None
    best, best_cnt = None, 0
    for s in sources:
        cnt = sum(1 for t in tokens if t in s)
        if cnt > best_cnt:
            best, best_cnt = s, cnt
    return best if best_cnt >= 1 else None


def main():
    docs = []
    for line in (BASE / "data" / "processed" / "documents.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        if d.get("type") == "question" and (d.get("answer") or "").strip()[:1] in "ABCD":
            docs.append(d)
    sample = random.sample(docs, min(N, len(docs)))
    print(f"sample={len(sample)}", flush=True)

    cited_total = matched_total = retrieved_total = 0
    no_cite = 0
    ret_lats, gen_lats, total_lats = [], [], []
    for i, d in enumerate(sample, 1):
        q = d["question"][:400]
        try:
            sres, t_ret = post("/api/search", {"query": q, "top_k": 5})
            cres, t_total = post("/api/chat", {"query": q})
        except Exception as e:  # noqa: BLE001
            print("err", e, flush=True)
            continue
        ans = cres.get("answer", "")
        sources = [c.get("source", "") for c in cres.get("citations", []) if c.get("source")]
        cited = extract_cited(ans)
        if not cited:
            no_cite += 1
        for c in cited:
            cited_total += 1
            if match(c, sources):
                matched_total += 1
        retrieved_total += len(sources)
        ret_lats.append(t_ret)
        gen_lats.append(max(0.0, t_total - t_ret))
        total_lats.append(t_total)
        if i % 20 == 0:
            print(f"  {i}/{len(sample)}", flush=True)

    n = len(ret_lats)
    p = matched_total / cited_total if cited_total else 0.0
    r = matched_total / retrieved_total if retrieved_total else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    result = {
        "n": n,
        "citation_precision": p,
        "citation_recall": r,
        "citation_f1": f1,
        "no_citation_rate": no_cite / n if n else 0.0,
        "avg_cited": cited_total / n if n else 0.0,
        "avg_retrieved": retrieved_total / n if n else 0.0,
        "retrieval_latency_s": sum(ret_lats) / n if n else 0.0,
        "generation_latency_s": sum(gen_lats) / n if n else 0.0,
        "total_latency_s": sum(total_lats) / n if n else 0.0,
    }
    print("\n=== 引用 + 延迟 ===", flush=True)
    for k, v in result.items():
        if isinstance(v, float):
            print(f"  {k:24s} {v:.4f}", flush=True)
        else:
            print(f"  {k:24s} {v}", flush=True)
    out = BASE / "data" / "eval" / "citation_latency.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved:", out, flush=True)


if __name__ == "__main__":
    main()
