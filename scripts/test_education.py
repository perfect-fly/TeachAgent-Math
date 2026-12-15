"""Regression tests for the opt-in v3 teaching unit, without student data."""

import unittest, tempfile, sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.learning.store import Problem, student_id
from src.education.unit import RESERVED, EXCLUDED
from src.education.service import StudyPractice
from scripts.check_education import audit


class Education(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = StudyPractice(Path(tmp.name) / "practice.db")
        self.uid = student_id(self.s.create())
        self.unit = self.s.unit

    def test_holdout(self):
        self.assertTrue(EXCLUDED.isdisjoint(self.s.items))
        self.assertEqual(self.s.count, self.s.search("")["total"])
        self.assertEqual(len(RESERVED), 15)
        for q in RESERVED:
            self.assertEqual(self.s.search(q)["total"], 0)
            with self.assertRaises(Problem):
                self.s.solution(self.uid, q)

    def test_item_content(self):
        info = audit(self.s)
        self.assertEqual(info["total"], 14)
        self.assertEqual(info["counts"]["card"], info["total"])
        self.assertEqual(info["counts"]["blank"], 0)

    def test_ownership(self):
        sid = self.s.start(self.uid)["id"]
        with self.assertRaises(Problem):
            self.s.check_step(self.uid, sid, 0)
        self.s.action(self.uid, sid, "hint1")
        with self.assertRaises(Problem):
            self.s.check_step(student_id(self.s.create()), sid, 0)
        self.assertFalse(self.s.check_step(self.uid, sid, 1)["correct"])
        self.assertTrue(self.s.check_step(self.uid, sid, 0)["correct"])
        self.assertFalse(self.s.action(self.uid, sid, "submit", "A")["result"]["independent"])
        with self.assertRaises(Problem):
            self.s.check_step(self.uid, sid, 0)

    def test_challenge_and_skip(self):
        for _ in range(2):
            q = self.s.start(self.uid)
            with self.s.connect() as db:
                truth = db.execute("SELECT choice FROM kg.questions WHERE id=?", (q["qid"],)).fetchone()[
                    0
                ]
            done = self.s.action(self.uid, q["id"], "submit", truth)
            self.assertTrue(done["result"]["independent"])
        c = self.s.start(self.uid)
        self.assertTrue(c["challenge"])
        self.assertEqual(c["bloom"], "分析")
        after = self.s.start(self.uid, skip_id=c["id"])
        self.assertFalse(after["challenge"])
        self.assertEqual(len(self.s.profile(self.uid)["history"]), 2)

    def test_api(self):
        from fastapi.testclient import TestClient
        from src.api import practice

        with patch.object(practice, "service", return_value=self.s), TestClient(practice.app) as c:
            t = c.post("/new").json()["token"]
            c.headers.update({"X-Practice-Key": t})
            sid = c.post("/start", json={}).json()["id"]
            self.assertEqual(c.post("/step", json={"id": sid, "value": 0}).status_code, 409)
            d = c.post("/action", json={"id": sid, "action": "hint1"}).json()
            self.assertIn("micro", d)
            self.assertEqual(c.post("/step", json={"id": sid, "value": False}).status_code, 422)
            self.assertTrue(c.post("/step", json={"id": sid, "value": 0}).json()["correct"])


if __name__ == "__main__":
    unittest.main()
