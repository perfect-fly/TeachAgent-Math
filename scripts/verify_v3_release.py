"""Verify the V3 release from local inputs without writing to user profiles."""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient
from src.api import practice
from scripts.kg_build_db import build, KG
from scripts.check_v3_guard import replay, confusion


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_mode(folder, unit):
    path = str(folder / "demo.sqlite")
    with patch.dict(
        os.environ, TEACH_LOCAL_DB=path, TEACH_EDU_DB=path, TEACH_EDU_ARM="E" if unit else ""
    ):
        practice.service.cache_clear()
        try:
            with TestClient(practice.app) as c:
                assert c.get("/").status_code == 200
                health = c.get("/health").json()
                assert health["count"] == (268 if unit else 908)
                assert c.get("/bank").json()["total"] == (268 if unit else 13068)
                c.headers.update({"X-Practice-Key": c.post("/new").json()["token"]})
                q = c.post("/start", json={}).json()
                response = c.post("/action", json=dict(id=q["id"], action="hint1")).json()
                assert response.get("hints")
                submit = c.post("/action", json=dict(id=q["id"], action="submit", choice="A")).json()
                assert not submit["result"]["independent"]
                assert submit["result"]["before"] == submit["result"]["after"]
                assert len(c.get("/profile").json()["history"]) == 1
                return health["count"]
        finally:
            practice.service.cache_clear()


def main():
    if not __debug__:
        raise RuntimeError("Do not run this check in optimized Python")
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work)
        with redirect_stdout(StringIO()):
            build(temp)
        artifacts = [p for p in temp.iterdir() if p.is_file()]
        for p in artifacts:
            if digest(p) != digest(KG / p.name):
                raise ValueError("Rebuild differs: " + p.name)
        print("Rebuild matched", len(artifacts), "files")
        for unit in [False, True]:
            print("Practice count:", check_mode(temp / str(unit), unit))
    metrics = confusion(replay(), "flagged")
    guard = json.loads((ROOT / "data/eval/v3/guard.json").read_bytes())
    assert metrics == guard["summary"]
    for name, value in guard["sha256"].items():
        assert digest(ROOT / name) == value, name
    print("Archive replay:", metrics)


if __name__ == "__main__":
    main()
