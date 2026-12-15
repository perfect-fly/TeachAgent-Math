"""Public-study reanalysis. No intervention or access to a learner profile."""

from pathlib import Path
import hashlib, json, argparse, csv, itertools, time, sys
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.learning.bkt import Params, update

OUT = ROOT / "data/eval/v3_evidence"
BAST = "https://raw.githubusercontent.com/obastani/GenAICanHarmLearning/2f63dae1a01d51453826fe07ef5cf6678e339588/"
OA = (
    "https://raw.githubusercontent.com/CAHLR/OATutor-GPT-Study/04a6ccd27b0731a5e012a577d795287b320c41c0/"
)
FILES = {
    "main_regressions/main_analysis.R": (
        BAST + "main_regressions/main_analysis.R",
        "cc4b648ab969789e5590983f7e4f8fdcf5d83916957716df8f8bbb29d1d5449c",
    ),
    "main_regressions/final_data.csv": (
        BAST + "main_regressions/final_data.csv",
        "430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a",
    ),
    "Participants.csv": (
        "https://ndownloader.figshare.com/files/41974569",
        "e6801fb72e0642df548d63fa75ec3487e3b4b283df5759ba2b70d7e2e41289c4",
    ),
    "src/components/problem-layout/HintSystem.js": (
        OA + "src/components/problem-layout/HintSystem.js",
        "911eb37cff697279c313f5dd71921ac96ad1efce875aa5c77668a5d188d5dd75",
    ),
    "src/models/BKT/BKT-brain.js": (
        OA + "src/models/BKT/BKT-brain.js",
        "4c1f100642b93127c0a30644600363587438b5ba7308ef3ae8d36bc52a06a53c",
    ),
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch(cache):
    for f, (url, h) in FILES.items():
        p = cache / f
        if not p.is_file():
            import requests

            for i in range(4):
                try:
                    r = requests.get(url, timeout=35)
                    r.raise_for_status()
                    if hashlib.sha256(r.content).hexdigest() != h:
                        raise ValueError(f"Checksum mismatch: {f}")
                    p.parent.mkdir(exist_ok=True, parents=True)
                    p.write_bytes(r.content)
                    break
                except requests.RequestException:
                    if i == 3:
                        raise
                    time.sleep(i + 1)
        if sha(p) != h:
            raise ValueError(f"Input differs: {f}")


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dummies(a):
    return (a[:, None] == np.unique(a)[1:]).astype(float)


def regression(cache):
    # main_analysis.R: main ITT. Cluster sandwich with finite sample HC1 correction.
    data = [i for i in rows(cache / "main_regressions/final_data.csv") if i["Honors"] == "0"]
    refs = [
        [0.137, 0.361, 0.802, 0.031, 0.032, 0.076, 0.389, 0.382],
        [-0.054, -0.004, 1.334, 0.022, 0.013, 0.069, 0.386, 0.379],
    ]
    result = {}
    for y, ref in zip(["Part2Tot", "Part3Tot"], refs):
        terms = ["GPTBase", "GPTTutor", "gpa_prev"]
        fe = ["teacher", "Session", "Grader", "Year"]
        use = [r for r in data if all(r[k] not in ("", "NA") for k in [y, *terms, *fe, "Class"])]
        col = lambda k: np.array([q[k] for q in use])
        n = len(use)
        X = np.column_stack(
            [np.ones(n), *[col(k).astype(float) for k in terms], *[dummies(col(k)) for k in fe]]
        )
        Y = col(y).astype(float)
        b, _, rank, _ = np.linalg.lstsq(X, Y, rcond=None)
        e = Y - X @ b
        cl = col("Class")
        scores = np.stack([X[cl == g].T @ e[cl == g] for g in np.unique(cl)])
        G = len(scores)
        bread = np.linalg.pinv(X.T @ X)
        cov = bread @ scores.T @ scores @ bread * (G / (G - 1)) * ((n - 1) / (n - rank))
        se = np.sqrt(np.diag(cov))[1:4]
        r2 = 1 - e @ e / np.sum((Y - Y.mean()) ** 2)
        adj = 1 - (1 - r2) * (n - 1) / (n - rank)
        actual = [*b[1:4], *se, r2, adj]
        result[y] = dict(
            n=n,
            students=len(set(col("Student ID"))),
            classes=G,
            rank=int(rank),
            terms=terms,
            estimates=b[1:4].tolist(),
            cluster_se=se.tolist(),
            R2=r2,
            adjusted=adj,
            paper=ref,
            match_3dp=[bool(round(v, 3) == t) for v, t in zip(actual, ref)],
        )
    return result


def ranked(gain, condition, subject):
    # Rank ANOVA with Type II main effects and a full-model denominator.
    rank = stats.rankdata(gain)
    n = len(rank)
    a = dummies(condition)
    b = dummies(subject)
    ab = np.stack([e * f for e in a.T for f in b.T], axis=1)

    def rss(*parts):
        xx = np.column_stack([np.ones(n), *parts])
        return np.sum((rank - xx @ np.linalg.lstsq(xx, rank, rcond=None)[0]) ** 2)

    full = rss(a, b, ab)
    add = rss(a, b)
    df = n - 12
    anova = {}
    for name, ss, k, ref in [
        ("condition", rss(b) - add, 2, 5.037),
        ("subject", rss(a) - add, 3, 6.737),
        ("interaction", add - full, 6, 0.901),
    ]:
        F = ss / k / (full / df)
        anova[name] = dict(
            F=F, p=stats.f.sf(F, k, df), df=[k, df], paper=ref, match=bool(round(F, 3) == ref)
        )
    dunn = {}
    groups = sorted(set(condition.tolist()))
    for a, b in itertools.combinations(groups, 2):
        x, z = rank[condition == a], rank[condition == b]
        sd = rank.std(ddof=1) * np.sqrt(1 / len(x) + 1 / len(z))
        dunn[a + " / " + b] = dict(p=2 * stats.norm.sf(abs(x.mean() - z.mean()) / sd))
    running = 0
    for i, k in enumerate(sorted(dunn, key=lambda k: dunn[k]["p"])):
        running = max(running, min(1, dunn[k]["p"] * (3 - i)))
        dunn[k]["holm"] = running
    return dict(anova=anova, dunn=dunn)


def oa(cache):
    data = rows(cache / "Participants.csv")
    col = lambda key: np.array([r[key] for r in data])
    pre, post, gain = [col(k).astype(float) for k in ["preTest", "postTest", "learningGain"]]
    condition, subject = col("condition"), col("lesson")
    groups = {}
    for k in np.unique(condition):
        take = condition == k
        groups[k] = dict(
            n=int(take.sum()),
            pre=pre[take].mean(),
            post=post[take].mean(),
            gain=gain[take].mean(),
            prepost_kruskal_p=stats.kruskal(pre[take], post[take]).pvalue,
        )
    return dict(
        n=len(data),
        groups=groups,
        primary=ranked(gain, condition, subject),
        rounded_column_check=ranked(post - pre, condition, subject),
        paper_within=["<0.001", "0.001", "0.192"],
        paper_dunn=[0.416, 0.011, 0.087],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    fetch(args.cache)
    if args.fetch:
        return
    import subprocess

    runner = Path(__file__).with_name("published_tutors.cjs")
    subprocess.run(["node", str(runner), str(args.cache)], check=True)
    js = json.loads((args.cache / "published_runs.json").read_bytes())
    ba = regression(args.cache)
    for k, r in zip(ba, ["reg2", "reg3"]):
        z = ba[k]
        v = np.array([z["n"], *z["estimates"], z["R2"], z["adjusted"]])
        z["original_lm_output"] = js[r]
        z["independent_max_difference"] = float(max(abs(v - np.asarray(js[r]))))
        assert z["independent_max_difference"] < 1e-8
    errors = []
    for i, history in enumerate(js["bkt"]):
        p = Params().prior
        for t, x in enumerate(history):
            p = update(p, bool(i & (1 << t)))
            errors.append(abs(x - p))
    assert len(errors) == 2048 and max(errors) < 1e-10
    paper = dict(
        inputs=FILES,
        script=sha(Path(__file__)),
        node_script=sha(runner),
        R=js["version"],
        analysis="Two published main ITT formulas executed via R, Python cluster HC1. OATutor JS update plus independent ranked analysis.",
        bastani=ba,
        oatutor=oa(args.cache),
        bkt_updates=len(errors),
        bkt_max_error=max(errors),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "papers.json").write_text(
        json.dumps(paper, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8"
    )
    print(ba, paper["bkt_max_error"])
    print(paper["oatutor"]["primary"])


if __name__ == "__main__":
    main()
