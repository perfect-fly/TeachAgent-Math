"""数据质量审计：统计 socratic / mathdial / gaokao 的规模、语言、轮数、可用性。"""
import json
import re
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"


def lang(s):
    zh = len(re.findall(r"[\u4e00-\u9fff]", s))
    en = len(re.findall(r"[a-zA-Z]", s))
    return zh, en


def brief(s, n=120):
    return re.sub(r"\s+", " ", s or "")[:n]


print("=" * 70)
print("[1] SocraTeach_single.json")
p = RAW / "socratic" / "data" / "SocraTeach_single.json"
d = json.loads(p.read_text(encoding="utf-8"))
print("  type:", type(d).__name__, "| 条数:", len(d))
vals = list(d.values()) if isinstance(d, dict) else d
first = vals[0]
print("  keys:", list(first.keys()))
turns = [len(v.get("history") or []) for v in vals if isinstance(v, dict)]
print("  history 轮数分布(前5):", Counter(turns).most_common(5))
zh = en = 0
for v in vals[:2000]:
    a, b = lang((v.get("prompt") or "") + (v.get("response") or ""))
    zh += a
    en += b
print(f"  语言(前2000条): 中文字符={zh}, 英文字母={en} → 英文占比≈{en / max(1, zh + en):.2%}")
print("  样例 prompt:", brief(first.get("prompt")))
print("  样例 response:", brief(first.get("response")))

print("=" * 70)
print("[2] SocraTeach_multi.json")
p = RAW / "socratic" / "data" / "SocraTeach_multi.json"
dm = json.loads(p.read_text(encoding="utf-8"))
print("  type:", type(dm).__name__, "| 条数:", len(dm))
vm = list(dm.values()) if isinstance(dm, dict) else dm
fm = vm[0]
print("  keys:", list(fm.keys()) if isinstance(fm, dict) else type(fm).__name__)
if isinstance(fm, dict):
    for k, v in fm.items():
        if isinstance(v, list):
            print(f"  字段 {k}: list, len={len(v)}")

print("=" * 70)
print("[3] MathDial test.jsonl")
p = RAW / "mathdial" / "data" / "test.jsonl"
lines = p.read_text(encoding="utf-8").splitlines()
print("  条数:", len(lines))
x = json.loads(lines[0])
print("  keys:", list(x.keys()))
conv = x.get("conversation")
if isinstance(conv, list):
    print("  conversation 轮数:", len(conv))
    for t in conv[:4]:
        print("    -", brief(str(t), 100))
print("  question:", brief(x.get("question")))
print("  student_incorrect_solution: 有" if x.get("student_incorrect_solution") else "  无")

print("=" * 70)
print("[4] documents.jsonl（高考真题）")
docs = [json.loads(line) for line in (BASE / "data" / "processed" / "documents.jsonl").open(encoding="utf-8")]
qs = [d for d in docs if d.get("type") == "question"]
print("  题目数:", len(qs))
has_ans = sum(1 for d in qs if (d.get("answer") or "").strip())
has_sol = sum(1 for d in qs if (d.get("solution") or "").strip())
mcq = sum(1 for d in qs if (d.get("answer") or "").strip()[:1] in "ABCD" and len((d.get("answer") or "").strip()) <= 3)
qlen = [len(d.get("question") or "") for d in qs]
print(f"  有答案: {has_ans} ({has_ans / len(qs):.1%})  有解析: {has_sol} ({has_sol / len(qs):.1%})")
print(f"  选择题(答案A-D): {mcq} ({mcq / len(qs):.1%})")
print(f"  题干长度: 平均 {sum(qlen) / len(qlen):.0f}, 中位 {sorted(qlen)[len(qlen) // 2]}")

print("=" * 70)
print("[5] mathtutorbench datasets")
for p in (RAW / "mathtutorbench").rglob("*"):
    if p.is_file() and p.suffix in (".jsonl", ".json", ".csv"):
        print("  ", p.relative_to(RAW), f"{p.stat().st_size / 1024:.0f} KB")
