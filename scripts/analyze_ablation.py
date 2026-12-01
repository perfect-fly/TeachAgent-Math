"""分析消融结果：base 错但 RAG 对的补救率、RAG 拖累率、两组都错的题。"""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
data = json.loads((BASE / "data" / "eval" / "ablation_results.json").read_text(encoding="utf-8"))
det = data["details"]

base = {i: d for i, d in enumerate(det["base"])}
rag = {i: d for i, d in enumerate(det["rag"])}
guided = {i: d for i, d in enumerate(det.get("guided", []))}

n = len(base)
base_ok = sum(1 for d in base.values() if d["ok"])
rag_ok = sum(1 for d in rag.values() if d["ok"])
both_ok = sum(1 for i in base if base[i]["ok"] and rag[i]["ok"])
both_fail = sum(1 for i in base if not base[i]["ok"] and not rag[i]["ok"])
rescue = sum(1 for i in base if not base[i]["ok"] and rag[i]["ok"])   # base错 RAG对
harm = sum(1 for i in base if base[i]["ok"] and not rag[i]["ok"])     # base对 RAG错

print(f"n = {n}")
print(f"base 正确: {base_ok} ({base_ok/n:.4f})")
print(f"rag  正确: {rag_ok} ({rag_ok/n:.4f})")
print(f"两组都对: {both_ok}")
print(f"两组都错: {both_fail}")
print(f"base错 -> RAG对 (补救): {rescue}")
print(f"base对 -> RAG错 (拖累): {harm}")
print()
print("=== 两组都错的题（前 8 道抽样）===")
cnt = 0
for i in base:
    if not base[i]["ok"] and not rag[i]["ok"]:
        print(f"[{i}] gold={base[i]['gold']} base_pred={base[i]['pred']} rag_pred={rag[i]['pred']}")
        cnt += 1
        if cnt >= 8:
            break

# 引导组：只统计是否给了引导性回答（非最终答案）
if guided:
    no_final = sum(1 for d in guided.values() if d["pred"] is None)
    print()
    print(f"=== 引导组 ===")
    print(f"n = {len(guided)}")
    print(f"未识别出最终选项（正常，引导不给答案）: {no_final} ({no_final/len(guided):.4f})")
    print(f"有引用的比例: {sum(1 for d in guided.values() if d['cit'])/len(guided):.4f}")
