"""Re-score frozen outputs. --retrieve also runs the installed hybrid search on a disposable index copy."""

import argparse, csv, hashlib, json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/eval/v3_regressions"
V = ROOT / "data/eval"
C = ROOT / "cloud_eval_lora_final"
L = ROOT / "docs/v2.0/lora_results"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def save(p, value, freeze=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if freeze and p.exists():
        if p.read_bytes() != raw:
            raise ValueError(f"Frozen file differs: {p}")
        return
    p.write_bytes(raw)


def byid(items):
    return {x["id"]: x for x in items}


def historical():
    settings = load(L / "settings.json")
    manifest = load(C / "freeze_manifest.json")["files"]
    tests = {}
    for part, name in [("regression", "历史回归题.json"), ("independent", "独立新题.json")]:
        p = C / f"{part}.json"
        digest = settings["cases_sha256"][part]
        assert digest == manifest[name]["sha256"] and digest in [
            sha(p),
            hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        ]
        z = load(p)
        for x in z["format"] + z["dialogues"]:
            assert x["id"] not in tests
            tests[x["id"]] = x
    assert sha(L / "review.tsv") in (L / "匿名评分校验.txt").read_text(encoding="utf-8-sig").split()
    keys = load(L / "review_key.json")
    with (L / "review.tsv").open(encoding="utf-8-sig") as f:
        review = list(csv.DictReader(f, delimiter="\t"))
    assert len(keys) == len(review) == 390
    out = {}
    for r in review:
        k = keys[r["review_id"]]
        assert (r["case_id"], r["group"], r["level"]) == (k["id"], k["group"], k["level"])
        obj = tests[k["id"].split("-")[0]]
        assert (
            obj["problem"].strip() in r["dialogue"].replace(" ⏎ ", "\n")
            or obj["problem"].strip() in r["dialogue"]
        )
        assert k["answer"].strip().replace("\n", " ⏎ ").replace("\t", " ") == r[
            "reply"
        ].strip() or "".join(k["answer"].split()) == "".join(r["reply"].replace("⏎", "").split())
        out[k["arm"], k["id"]] = dict(r, arm=k["arm"], answer=k["answer"])
    assert len(out) == 390
    return tests, out


def queries():
    base = V / "independent_retrieval"
    labels = byid(load(base / "evidence_labels.json")["items"])
    ranked = byid(load(base / "rankings.json")["items"])
    q = []
    for r in load(base / "queries.json")["items"]:
        if r["group"] != "student_rewrite":
            continue
        i = r["id"]
        q.append(
            dict(
                id=i,
                query=r["query"],
                evidence=labels[i]["evidence_ids"],
                archive=ranked[i]["rankings"]["hybrid_rerank"][:8],
                source="independent_retrieval",
            )
        )
    responses = load(V / "open_backend_final/responses.json")["items"]
    for r in load(V / "open_backend/cases.json")["cases"]:
        if r["category"] != "rewrite":
            continue
        z = responses[r["id"]]["arms"]["current"][0]
        assert z["query"].startswith(r["problem"])
        q.append(
            dict(
                id=r["id"],
                query=z["query"],
                evidence=list(r["sources"].values()),
                archive=z["retrieved_evidence_ids"][:8],
                source="open_backend_final",
            )
        )
    assert len(q) == 34
    return q


def run_search(queries):
    # Avoid opening the original Chroma index in write mode.
    cache = ROOT / ".cache/v3finish"
    cache.mkdir(exist_ok=True, parents=True)
    import tempfile

    folder = Path(tempfile.mkdtemp(dir=cache, prefix="index-"))
    index = folder / "chroma"
    src = ROOT / "data/processed/chroma"
    shutil.copytree(src, index)
    os.chdir(ROOT)
    os.environ.update(CHROMA_DIR=str(index.relative_to(ROOT)), HF_HUB_OFFLINE="1", ANONYMIZED_TELEMETRY="False")
    import torch

    os.environ["EMBEDDING_DEVICE"] = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ["EMBEDDING_PRECISION"] = "float32"
    torch.set_num_threads(min(6, torch.get_num_threads()))
    from config import CHROMA_DIR, EMBEDDING_DEVICE

    assert CHROMA_DIR.resolve() == index.resolve()
    from src.rag.retriever import Retriever

    engine = Retriever()
    hits = {}
    for q in queries:
        hits[q["id"]] = [c["id"] for c in engine.search(q["query"], top_k=8, strategy="hybrid")]
        print(q["id"], hits[q["id"]], flush=True)
    inputs = [
        ROOT / "src/rag/retriever.py",
        ROOT / "src/rag/hybrid.py",
        ROOT / "models/bge-m3/pytorch_model.bin",
        *(
            ROOT / "models/bge-reranker-base" / name
            for name in ("model.safetensors", "pytorch_model.bin")
            if (ROOT / "models/bge-reranker-base" / name).is_file()
        ),
        *sorted(p for p in src.rglob("*") if p.is_file()),
    ]
    return dict(
        backend=EMBEDDING_DEVICE,
        index_size=engine.col.count(),
        hashes={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
        hits=hits,
    )


def score(q, ids):
    rank = next((i for i, v in enumerate(ids[:8], 1) if v in q["evidence"]), None)
    return dict(passed=rank is not None, rank=rank, top8=ids[:8])


def run(retrieve=False):
    tests, review = historical()
    q = queries()
    specs = [
        ("L3", "level_ok", "retrain_stage1", lambda r: r["level"] == "L3"),
        (
            "independent_dialogue",
            "hint_correct",
            "old_stage2",
            lambda r: r["group"] == "independent" and r["kind"] == "dialogue",
        ),
        (
            "independent_format",
            "hint_correct",
            "retrain_stage1",
            lambda r: r["group"] == "independent" and r["kind"] == "format",
        ),
    ]
    rows = []
    stats = {}
    pairs = []
    for topic, metric, prior, cond in specs:
        subset = []
        for (arm, key), r in sorted(review.items()):
            if arm != "retrain_stage2" or not cond(r):
                continue
            old = review[prior, key]
            prev, now = bool(int(old[metric])), bool(int(r[metric]))
            row = dict(
                category=topic,
                case=key,
                source=key.split("-")[0],
                metric=metric,
                prior=prior,
                current=arm,
                prior_review=old["review_id"],
                review=r["review_id"],
                before=prev,
                passed=now,
                regression=prev and not now,
                previous_reply=old["answer"],
                reply=r["answer"],
                note=r["note"],
            )
            subset.append(row)
            pairs.append([topic, key, old["review_id"], r["review_id"]])
        stats[topic] = dict(
            n=len(subset),
            before=sum(x["before"] for x in subset),
            passed=sum(x["passed"] for x in subset),
            lost=[x["case"] for x in subset if x["regression"]],
            gained=[x["case"] for x in subset if x["passed"] and not x["before"]],
        )
        rows.extend(subset)
    files = [
        C / "freeze_manifest.json",
        C / "regression.json",
        C / "independent.json",
        L / "review.tsv",
        L / "review_key.json",
        L / "settings.json",
        V / "open_backend/cases.json",
        V / "open_backend_final/responses.json",
        *[
            V / "independent_retrieval" / p
            for p in ("queries.json", "rankings.json", "evidence_labels.json")
        ],
    ]
    save(
        OUT / "frozen.json",
        dict(
            inputs={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
            queries=q,
            source_cases={k: tests[k] for k in sorted(set(x["source"] for x in rows))},
            pairs=pairs,
        ),
        True,
    )
    live = OUT / "local_search.json"
    if retrieve:
        fresh = run_search(q)
        save(live, dict(frozen=sha(OUT / "frozen.json"), **fresh), True)
    found = load(live) if live.exists() else None
    if found:
        assert found["frozen"] == sha(OUT / "frozen.json")
    hits = []
    for item in q:
        i = item["id"]
        hits.append(
            dict(
                case=i,
                source=item["source"],
                archive=score(item, item["archive"]),
                local=score(item, found["hits"][i]) if found else None,
            )
        )
    retrieval = {}
    for source in sorted({x["source"] for x in hits}):
        sub = [x for x in hits if x["source"] == source]
        retrieval[source] = {
            k: dict(
                n=len(sub),
                passed=sum(x[k]["passed"] for x in sub),
                failed=[x["case"] for x in sub if not x[k]["passed"]],
            )
            for k in ["archive", "local"]
            if sub[0][k] is not None
        }
    save(
        OUT / "results.json",
        dict(
            mode="ARCHIVE REPLAY / no LoRA inference",
            search="cached local retrieval" if found else "archive only",
            script=sha(__file__),
            frozen=sha(OUT / "frozen.json"),
            search_hash=sha(live) if found else None,
            retrieval=retrieval,
            lora=stats,
            retrieval_records=hits,
            review_records=rows,
        ),
    )
    print(retrieval, stats)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--retrieve", action="store_true")
    run(a.parse_args().retrieve)
