"""论文风指标图：Wilson 置信区间、统一配色、衬线字体、300dpi、PNG+SVG+PDF。"""
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "data" / "eval" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# 论文风字体：Latin 用 Times，中文回退宋体/雅黑
for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simsun.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "SimSun", "Microsoft YaHei"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.linewidth": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
})

# 色盲友好配色
C = {
    "base": "#0072B2",
    "rag": "#D55E00",
    "good": "#009E73",
    "bad": "#CC79A7",
    "gray": "#999999",
    "blue": "#56B4E9",
    "yellow": "#E69F00",
}


def wilson(k, n, z=1.96):
    """Wilson 置信区间。"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def load(name):
    p = BASE / "data" / "eval" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save(fig, name):
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


# ---------- 图1：检索指标（含 Wilson CI） ----------
def fig_retrieval():
    metrics = [("Recall@1", 1854, 2000), ("Recall@5", 1981, 2000), ("Recall@10", 1990, 2000)]
    labels = [m[0] for m in metrics]
    vals = [m[1] / m[2] for m in metrics]
    errs = []
    for _, k, n in metrics:
        lo, hi = wilson(k, n)
        errs.append([vals[len(errs)] - lo, hi - vals[len(errs)]])

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(labels, vals, color=[C["base"], C["good"], C["blue"]], width=0.55,
                  yerr=np.array(errs).T, capsize=4, error_kw={"linewidth": 0.8, "ecolor": "#333333"})
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v*100:.2f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0.9, 1.005)
    ax.set_ylabel("Score")
    ax.set_title("Retrieval performance (2,000 questions, self-retrieval)", fontsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "paper_fig1_retrieval")


# ---------- 图2：Base vs RAG（多 judge，含 CI） ----------
def fig_ablation():
    glm = load("judge_glm_results.json")
    ds = load("judge_results.json")
    v1 = load("ablation_results_300_v1.json")
    v2 = load("ablation_results.json")

    settings = []
    if v1 and "summary" in v1:
        settings.append(("Regex\n(300)", v1["summary"]["base"]["acc"], v1["summary"]["rag"]["acc"], 300, 300))
    if v2 and "summary" in v2:
        settings.append(("Regex\n(100)", v2["summary"]["base"]["acc"], v2["summary"]["rag"]["acc"], 100, 100))
    if ds:
        settings.append(("DeepSeek\nJudge (100)", ds["base_acc"], ds["rag_acc"], 100, 100))
    if glm:
        settings.append(("GLM\nJudge (100)", glm["base_acc"], glm["rag_acc"], 100, 100))

    labels = [s[0] for s in settings]
    base_vals = [s[1] for s in settings]
    rag_vals = [s[2] for s in settings]
    base_err, rag_err = [], []
    for s in settings:
        n = s[3]
        k = round(s[1] * n)
        lo, hi = wilson(k, n)
        base_err.append([max(0.0, s[1] - lo), max(0.0, hi - s[1])])
        n2 = s[4]
        k2 = round(s[2] * n2)
        lo, hi = wilson(k2, n2)
        rag_err.append([max(0.0, s[2] - lo), max(0.0, hi - s[2])])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, base_vals, w, label="Base (no RAG)", color=C["base"],
           yerr=np.array(base_err).T, capsize=3, error_kw={"linewidth": 0.7, "ecolor": "#333333"})
    ax.bar(x + w / 2, rag_vals, w, label="+RAG", color=C["rag"],
           yerr=np.array(rag_err).T, capsize=3, error_kw={"linewidth": 0.7, "ecolor": "#333333"})
    for i, (b, r) in enumerate(zip(base_vals, rag_vals)):
        ax.text(i - w / 2, b + 0.012, f"{b*100:.0f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + w / 2, r + 0.012, f"{r*100:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.7, 1.08)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) Base vs. RAG under different evaluation protocols", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)

    ax2 = axes[1]
    if glm:
        rows = glm["rows"]
        both = sum(1 for r in rows if r["judge_base"] == r["gold"] and r["judge_rag"] == r["gold"])
        rescue = sum(1 for r in rows if r["judge_base"] != r["gold"] and r["judge_rag"] == r["gold"])
        harm = sum(1 for r in rows if r["judge_base"] == r["gold"] and r["judge_rag"] != r["gold"])
        both_fail = len(rows) - both - rescue - harm
        cats = ["Both\ncorrect", "RAG\nrescue", "RAG\nharm", "Both\nwrong"]
        vals = [both, rescue, harm, both_fail]
        cols = [C["good"], C["base"], C["bad"], C["gray"]]
        bars = ax2.bar(cats, vals, color=cols, width=0.6)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, str(v), ha="center", va="bottom", fontsize=10)
        ax2.set_title("(b) Paired outcomes (GLM judge, n=100)", fontsize=9)
        ax2.set_ylabel("Number of questions")
        ax2.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    save(fig, "paper_fig2_ablation")


# ---------- 图3：延迟 + 可信度 ----------
def fig_runtime():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    ax = axes[0]
    bars = ax.bar(["Base", "+RAG"], [4.0, 6.0], color=[C["base"], C["rag"]], width=0.5)
    for b, v in zip(bars, [4.0, 6.0]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.1f}s", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Average latency (s)")
    ax.set_title("(a) Response latency", fontsize=9)
    ax.set_ylim(0, 8)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)

    ax2 = axes[1]
    bars = ax2.bar(["Citation\nrate", "sympy\ntrigger"], [1.0, 0.143], color=[C["good"], C["yellow"]], width=0.5)
    for b, v in zip(bars, [1.0, 0.143]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=10)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Ratio")
    ax2.set_title("(b) Trustworthiness (RAG)", fontsize=9)
    ax2.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    save(fig, "paper_fig3_runtime")


def fig_retrieval_ablation():
    data = load("retrieval_ablation.json")
    if not data:
        return
    order = [k for k in ["dense", "hybrid", "hybrid+rerank"] if k in data]
    labels = {"dense": "Dense\n(BGE-M3)", "hybrid": "Hybrid\n(BM25+RRF)", "hybrid+rerank": "Hybrid\n+Rerank"}
    x = np.arange(len(order))
    metrics = [("Recall@1", "Recall@1"), ("Recall@5", "Recall@5"), ("MRR", "MRR")]
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = [C["base"], C["good"], C["rag"]]
    for j, (key, name) in enumerate(metrics):
        vals = [data[o][key] for o in order]
        ax.bar(x + (j - 1) * w, vals, w, label=name, color=colors[j])
        for xi, v in zip(x, vals):
            ax.text(xi + (j - 1) * w, v + 0.003, f"{v*100:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[o] for o in order], fontsize=8)
    ax.set_ylim(0.90, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("Retrieval component ablation (n=300)", fontsize=10)
    ax.legend(fontsize=7, ncol=3, loc="lower center")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "paper_fig4_retrieval_ablation")


if __name__ == "__main__":
    fig_retrieval()
    fig_ablation()
    fig_runtime()
    fig_retrieval_ablation()
    print("saved to:", OUT)
    for f in sorted(OUT.glob("paper_fig*")):
        print(" ", f.name)
