"""Independent real-response benchmark, never write public students into practice."""

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.learning.bkt import Params, predict, update
from src.learning.corpus import DATA

URL = "https://raw.githubusercontent.com/CAHLR/pyBKT-examples/master/data/as.csv"
HASH = "f22e3fb7872c1784ce93b0f9ebabbe0cbcac4f896fd8b4a11667b9715d77dbdc"
OUT = DATA / "eval/v3"


def split(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH:
        raise ValueError("unexpected public dataset hash")
    # Multiple skills can share one order_id. Take only unambiguous single-skill orders.
    orders = {}
    with path.open(encoding="latin1", newline="") as f:
        for r in csv.DictReader(f):
            if r["original"] != "1" or r["first_action"] != "0" or r["correct"] not in ("1", "0"):
                continue
            key = (r["user_id"], int(r["order_id"]))
            value = r["skill_id"], int(r["correct"])
            if key in orders and orders[key] != value:
                orders[key] = None
            else:
                orders[key] = value
    groups = [defaultdict(list), defaultdict(list)]
    users = [set(), set()]
    for (user, _order), v in sorted(orders.items()):
        if not v or not v[0].isdigit():
            continue
        group = int(int(hashlib.sha256(user.encode()).hexdigest()[:8], 16) % 5 == 0)
        users[group].add(user)
        groups[group][user, v[0]].append(v[1])
    assert not users[0] & users[1]
    return groups, [len(s) for s in users]


def fit(sequences):
    # Exact likelihood of a grid of 81 parameter sets, vectorized by time step.
    grid = np.array(
        list(product([0.15, 0.4, 0.65], [0.02, 0.08, 0.18], [0.1, 0.25, 0.4], [0.08, 0.18, 0.28]))
    )
    p0, learn, guess, slip = grid.T
    sequences = sorted(sequences, key=len, reverse=True)
    p = np.tile(p0, (len(sequences), 1))
    losses = np.zeros(len(grid))
    for batch in zip_longest_sequences(sequences):
        p = p[: len(batch)]
        y = np.array(batch, dtype=bool)[:, None]
        pred = p * (1 - slip) + (1 - p) * guess
        like = np.where(y, pred, 1 - pred)
        losses -= np.log(like).sum(axis=0)
        post = p * np.where(y, 1 - slip, slip) / like
        p = post + (1 - post) * learn
    return Params(*grid[int(np.argmin(losses))])


def zip_longest_sequences(sequences):
    n = len(sequences)
    for t in range(len(sequences[0])):
        while n and len(sequences[n - 1]) <= t:
            n -= 1
        yield [sequences[j][t] for j in range(n)]


def metrics(y, p):
    n = len(y)
    scores = defaultdict(Counter)
    for a, b in zip(y, p, strict=True):
        scores[b][a] += 1
    wins = neg = 0
    for v in sorted(scores):
        a, b = scores[v][0], scores[v][1]
        wins += b * (neg + 0.5 * a)
        neg += a
    return dict(
        n=n,
        auc=round(wins / (neg * (n - neg)), 5),
        log_loss=round(
            -sum(math.log(max(1e-9, b if a else 1 - b)) for a, b in zip(y, p, strict=True)) / n, 5
        ),
        brier=round(sum((a - b) ** 2 for a, b in zip(y, p, strict=True)) / n, 5),
    )


def main():
    (train, test), counts = split(DATA / "raw/knowledge_tracing/as.csv")
    skills = defaultdict(list)
    for (_, skill), seq in train.items():
        skills[skill].append(seq)
    configs = {}
    base = {}
    for skill, seqs in skills.items():
        size = sum(map(len, seqs))
        if size >= 300 and len(seqs) >= 30:
            configs[skill] = fit(seqs)
            base[skill] = (sum(sum(s) for s in seqs) + 1) / (size + 2)
    y, baseline, trained, default = [], [], [], []
    for (_, skill), seq in test.items():
        if skill not in configs:
            continue
        config = configs[skill]
        p = config.prior
        demo = Params().prior
        for t, correct in enumerate(seq):
            # Predict using only earlier attempts. First item supplies initial evidence.
            if t:
                y.append(correct)
                baseline.append(base[skill])
                trained.append(predict(p, config))
                default.append(predict(demo))
            p = update(p, correct, config)
            demo = update(demo, correct)
    report = dict(
        dataset=URL,
        sha256=HASH,
        users_train_test=counts,
        student_overlap=0,
        skills=len(configs),
        train_observations=sum(len(s) for (_, k), s in train.items() if k in configs),
        baseline=metrics(y, baseline),
        demo=metrics(y, default),
        fitted=metrics(y, trained),
    )
    print(report)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "public_bkt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    (OUT / "public_params.json").write_text(
        json.dumps({k: v._asdict() for k, v in configs.items()}, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
