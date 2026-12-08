"""Draw the frozen 60-query retrieval comparison from archived counts."""
from html import escape
import json
from pathlib import Path

P=Path(__file__).resolve().parents[1]/"data/eval"
old=json.loads((P/"independent_retrieval/results.json").read_text(encoding="utf-8"))
gate=json.loads((P/"retrieval_fusion_gate/fixed60_results.json").read_text(encoding="utf-8"))
assert old["query_sha256"]==gate["query_sha256"] and old["corpus_sha256"]==gate["corpus_sha256"]
assert old["label_sha256"]==gate["label_sha256"]
arms=[
    ("v1 原检索","#53667a",old["summary"]["all"]["online_v1"]),
    ("混合 + 重排","#936000",old["summary"]["all"]["hybrid_rerank"]),
    ("混合 + 重排 + 分差补位","#086659",gate["summary"]["all"]["margin_1"]),
]
width,height=730,390
title="冻结 60 题：证据命中数"
rows=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{title}">',
      '<rect width="730" height="390" fill="#fff"/>',
      '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" font-size="15" fill="#263444">',
      f'<text x="42" y="37" font-size="22" font-weight="bold">{title}</text>']
def yy(n): return 283-n*3.2
def xx(k): return 100+(k-1)*75
for i in range(0,61,10):
    y=yy(i)
    rows.extend([f'<line x1="86" x2="638" y1="{y}" y2="{y}" stroke="#dbe2e8"/>',
                 f'<text x="75" y="{y+5}" text-anchor="end">{i}</text>'])
for k in (1,5,8):
    rows.append(f'<text x="{xx(k)}" y="313" text-anchor="middle">Hit@{k}</text>')
for arm_index,(label,color,vals) in enumerate(arms):
    counts=[vals[f"hit_at_{k}"] for k in (1,5,8)]
    points=[(xx(k),yy(n)) for k,n in zip((1,5,8),counts)]
    joined=" ".join(f"{x},{y}" for x,y in points)
    rows.append(f'<polyline points="{joined}" fill="none" stroke="{color}" stroke-width="3"/>')
    for (x,y),count in zip(points,counts):
        dy=(-8,-12,17)[arm_index]
        rows.extend([f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>',
                     f'<text x="{x+7}" y="{y+dy}" fill="{color}">{count}</text>'])
    x=88+arm_index*175
    rows.extend([f'<line x1="{x}" x2="{x+17}" y1="354" y2="354" stroke="{color}" stroke-width="3"/>',
                 f'<text x="{x+23}" y="359">{escape(label)}</text>'])
rows.append("</g></svg>")
(P/"v2_final/retrieval_curve.svg").write_text("\n".join(rows)+"\n",encoding="utf-8")
