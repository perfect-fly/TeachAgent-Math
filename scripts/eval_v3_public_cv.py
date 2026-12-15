"""Exploratory five-fold student-wise cross-validation. Never store learner identifiers."""

import hashlib
import json
import sys
from pathlib import Path
from collections import defaultdict
import random
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.learning.bkt import DEFAULT, predict, update
from scripts import eval_bkt_public as source

OUT = ROOT / "data/eval/v3_learning"
DATA = ROOT / "data/raw/knowledge_tracing/as.csv"


def fold(user):
    return int(hashlib.sha256(user.encode()).hexdigest()[:8], 16) % 5


def split(all_rows, index):
    groups = [{}, {}]
    people = [set(), set()]
    for key, seq in all_rows.items():
        i = int(fold(key[0]) == index)
        groups[i][key] = seq
        people[i].add(key[0])
    assert people[0].isdisjoint(people[1])
    return groups, [len(g) for g in people]


SEED = 4519


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(*parts):
    return random.Random(":".join(map(str, (SEED, *parts)))).random()


def benchmark(train, test, counts):

    grouped = defaultdict(list)
    for (_, k), seq in train.items():
        grouped[k].append(seq)
    cfg, base = {}, {}
    for k, seqs in grouped.items():
        m = sum(map(len, seqs))
        if m >= 300 and len(seqs) >= 30:
            cfg[k] = source.fit(seqs)
            base[k] = (sum(map(sum, seqs)) + 1) / (m + 2)

    ys = []
    preds = defaultdict(list)
    logs = defaultdict(list)
    for (user, k), seq in test.items():
        if k not in cfg:
            continue
        params = cfg[k]
        p = params.prior
        demo = DEFAULT.prior
        for t, y in enumerate(seq):
            if t:
                ys.append(y)
                scores = dict(mean=base[k], default=predict(demo), fitted=predict(p, params))
                for key, score in scores.items():
                    preds[key].append(score)
                # Lower value = higher estimated error risk. Common seeded tie breaks.
                logs[user].append(
                    (
                        1 - y,
                        sample(user, k, t, "ties"),
                        dict(
                            random=1, previous=seq[t - 1], previous_mean=seq[t - 1] + base[k], **scores
                        ),
                    )
                )
            demo = update(demo, y)
            p = update(p, y, params)
    metrics = {k: source.metrics(ys, v) for k, v in preds.items()}
    # A fixed per-learner retrospective budget, nearest 20% with no minimum.
    keys = ("random", "previous", "mean", "default", "fitted", "previous_mean")
    counts_per_user = []
    for events in logs.values():
        budget = (len(events) + 2) // 5
        hits = [sum(x[0] for x in sorted(events, key=lambda x: (x[2][k], x[1]))[:budget]) for k in keys]
        counts_per_user.append([budget, sum(x[0] for x in events), *hits])
    a = np.array(counts_per_user, dtype=int)
    total = a.sum(axis=0)
    rng = np.random.default_rng(SEED)
    samples = np.vstack([a[rng.integers(0, len(a), size=(250, len(a)))].sum(axis=1) for _ in range(20)])

    def compare(i, j):
        d = (samples[:, i] - samples[:, j]) / samples[:, 0] * 100
        return dict(
            pp=round(100 * (int(total[i]) - int(total[j])) / int(total[0]), 3),
            interval=np.quantile(d, [0.025, 0.975]).round(3).tolist(),
        )

    return dict(
        users_train_test=counts,
        scored_users=len(logs),
        budgeted_users=int((a[:, 0] > 0).sum()),
        skills=len(cfg),
        rows=len(ys),
        errors=int(total[1]),
        budget=int(total[0]),
        metrics=metrics,
        precision_delta_vs_previous={k: compare(i, 3) for i, k in enumerate(keys, 2)},
        fitted_vs_previous_mean=compare(2 + keys.index("fitted"), 2 + keys.index("previous_mean")),
        targeting={
            k: dict(
                hits=int(total[i]),
                precision=round(float(total[i] / total[0]), 5),
                recall=round(float(total[i] / total[1]), 5),
            )
            for i, k in enumerate(keys, 2)
        },
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (tr, te), counts = source.split(DATA)
    all_rows = dict(sorted({**tr, **te}.items(), key=lambda kv: kv[0][0]))
    original = json.loads((ROOT / "scripts/fixtures/public_fold0.json").read_bytes())
    folds = []
    for f in range(5):
        # The original benchmark fits 81 candidates per skill using only the four training folds.
        sub = split(all_rows, f)
        if f == 0:
            assert sub[0] == [tr, te] and sub[1] == counts
        res = benchmark(*sub[0], sub[1])
        if f == 0:
            assert res == original, "Fold zero differed from v3"
        print(
            f,
            res["scored_users"],
            res["rows"],
            res["metrics"]["fitted"]["auc"],
            res["fitted_vs_previous_mean"],
            flush=True,
        )
        folds.append(res)
    totals = {
        k: sum(f[k] for f in folds)
        for k in ["scored_users", "budgeted_users", "rows", "budget", "errors"]
    }
    totals["targeting"] = {}
    for method in folds[0]["targeting"]:
        hits = sum(f["targeting"][method]["hits"] for f in folds)
        totals["targeting"][method] = dict(
            hits=hits, precision=hits / totals["budget"], recall=hits / totals["errors"]
        )
    totals["macro_auc"] = {
        m: sum(f["metrics"][m]["auc"] for f in folds) / 5 for m in folds[0]["metrics"]
    }
    assert sum(f["users_train_test"][1] for f in folds) == sum(counts)
    report = dict(
        status="REAL_PUBLIC_RESPONSES_RETROSPECTIVE_EXPLORATORY",
        split="sha256(user)[:8] modulo 5, no overlapping learners between test folds. Fold 0 repeats v3.",
        data_sha256=sha(DATA),
        script_sha256=sha(Path(__file__)),
        source_sha256=sha(Path(source.__file__)),
        seed=SEED,
        folds=folds,
        summary=totals,
    )
    (OUT / "public_cv.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(totals)


if __name__ == "__main__":
    main()
