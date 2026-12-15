"""Offline acceptance tests for the curriculum and the browser-facing API."""

import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient

from src.api import practice
from src.learning.bkt import DEFAULT, predict, update
from src.learning.corpus import KG, parse_paper
from src.learning.store import POOL, Practice, Problem, student_id
from src.learning.topics import HINTS


class LearningTests(unittest.TestCase):
    def test_full_title_and_answers(self):
        paper = """### 第 15 题（15 分）
**题目**（15 分）：
（1）第一问
（2）第二问
**解析**
完整过程
**答案（1）：甲**
**答案（2）：乙**
### 第 16 题（选择题）
**题目** 计算题
**解析** 解析
**答案：C**
"""
        a, b = list(parse_paper(paper, "gaokao/2025/数学_文_含解析.md"))
        self.assertEqual(a["answers"], ["（1）：甲", "（2）：乙"])
        self.assertEqual(len(a["children"]), 2)
        self.assertNotIn("计算题", a["question"])
        c = list(parse_paper(paper, "gaokao/2025/数学_理_含解析.md"))[0]
        self.assertNotEqual(c["id"], a["id"])
        self.assertFalse(b["choice"])  # 'C' alone cannot establish four choices.

    def test_bkt(self):
        self.assertAlmostEqual(predict(0.35), 0.4775)
        self.assertAlmostEqual(update(0.35, True), 0.700523560209424)
        self.assertAlmostEqual(update(0.35, False), 0.17894736842105)
        for a in [True, False] * 100:
            self.assertTrue(0 <= update(0.8, a) <= 1)


@unittest.skipUnless((KG / "kg.sqlite").is_file(), "Run kg_build_db.py to create the local curriculum")
class PracticeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.svc = Practice(Path(folder.name) / "learner.sqlite")
        self.stu = student_id(self.svc.create())
        self.first = self.svc.start(self.stu)

    def test_before_submit(self):
        q = self.first
        for step in ["hint1", "hint2", "hint1"]:
            q = self.svc.action(self.stu, q["id"], step)
            self.assertFalse({"result", "solution", "choice", "answer", "feedback"} & set(q))
        self.assertEqual(q["level"], 2)
        self.assertEqual(self.svc.start(self.stu)["id"], q["id"])
        r = self.svc.action(self.stu, q["id"], "submit", "C")["result"]
        self.assertFalse(r["independent"])
        self.assertEqual(r["before"], r["after"])
        self.assertFalse(any(s["n"] for s in self.svc.profile(self.stu)["skills"]))

    def test_reveal(self):
        r = self.svc.action(self.stu, self.first["id"], "reveal")["result"]
        self.assertIsNone(r["correct"])
        self.assertFalse(r["independent"])
        self.assertEqual(r["before"], r["after"])

    def test_one_update_even_on_retry(self):
        with ThreadPoolExecutor(3) as pool:
            results = list(
                pool.map(lambda c: self.svc.action(self.stu, self.first["id"], "submit", c), "ABC")
            )
        self.assertEqual(len({r["result"]["choice"] for r in results}), 1)
        self.assertEqual(len(self.svc.profile(self.stu)["history"]), 1)
        self.assertEqual(sum(s["n"] for s in self.svc.profile(self.stu)["skills"]), 1)

    def test_adaptive_retry_and_weakness(self):
        q = self.first
        with self.svc.connect() as db:
            key = db.execute("SELECT choice FROM kg.questions WHERE id=?", (q["qid"],)).fetchone()[0]
        wrong = next(c for c in "ABCD" if c != key)
        r = self.svc.action(self.stu, q["id"], "submit", wrong)
        self.assertLess(r["result"]["after"], DEFAULT.prior)
        other = self.svc.start(self.stu)
        self.assertEqual(other["kp"], q["kp"])
        self.assertEqual(other["recommended"], 2)
        self.assertNotEqual(other["qid"], q["qid"])

    def test_independent_profiles_and_erasure(self):
        other = student_id(self.svc.create())
        with self.assertRaises(Problem):
            self.svc.action(other, self.first["id"], "submit", "B")
        self.svc.action(self.stu, self.first["id"], "submit", "D")
        self.svc.erase(self.stu)
        with self.assertRaises(Problem):
            self.svc.profile(self.stu)
        with self.svc.connect() as db:
            for table in ["attempts", "sessions", "student_mastery", "teaching_actions"]:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM " + table).fetchone()[0], 0)
        self.assertFalse(self.svc.profile(other)["history"])

    def test_bank_blocks_viewed_answer(self):
        test = self.svc.search("第15题", 2025)
        self.assertEqual(len(test["rows"]), 2)
        for r in test["rows"]:
            self.assertFalse({"answer", "solution", "choice"} & set(r))
            self.assertTrue(self.svc.solution(self.stu, r["id"])["answer"])
        first = self.first
        self.svc.solution(self.stu, first["qid"])
        with self.assertRaises(Problem):
            self.svc.action(self.stu, first["id"], "submit", "B")
        self.assertNotEqual(self.svc.start(self.stu)["qid"], first["qid"])
        self.assertFalse(self.svc.profile(self.stu)["history"])

    def test_first_feedback(self):
        r = self.svc.action(self.stu, self.first["id"], "submit", "B")["result"]
        self.assertIn("多选了6", r["feedback"])

    def test_prereq(self):
        found = self.svc.graph("用导数研究函数单调性")[0]
        self.assertIn("函数单调性", {n["name"] for n in found["parents"]})
        self.assertTrue(found["available"])

    def test_data_integrity_and_no_answer_in_initial_payload(self):
        with self.svc.connect() as db:
            self.assertFalse(db.execute("PRAGMA kg.foreign_key_check").fetchall())
            rows = db.execute(POOL + " WHERE q.practice=1 AND q.id<>?", (self.svc.hold,)).fetchall()
            self.assertEqual(len(rows), self.svc.count)
            for q in rows:
                self.assertIn(q["choice"], list("ABCD"))
                self.assertIn(q["name"], HINTS)
                self.assertTrue(q["solution"])
                for level in [0, 2]:
                    dto = self.svc.display(
                        db,
                        dict(
                            student=self.stu,
                            qid=q["id"],
                            kp=q["kp"],
                            id="test",
                            level=level,
                            done=0,
                            reason="test",
                        ),
                    )
                    self.assertFalse({"result", "solution", "choice", "answer", "feedback"} & set(dto))
                    self.assertNotIn("**答案", dto["question"])
                    self.assertNotIn("【答案】", dto["question"])

    def test_api_local(self):
        with patch.object(practice, "service", return_value=self.svc), TestClient(practice.app) as c:
            self.assertEqual(c.get("/health").status_code, 200)
            self.assertEqual(c.get("/profile").status_code, 401)
            self.assertEqual(c.post("/new", headers={"Origin": "https://example.org"}).status_code, 403)
            token = c.post("/new").json()["token"]
            c.headers.update({"X-Practice-Key": token})
            sid = c.post("/start", json={}).json()["id"]
            bad = c.post("/action", json={"id": sid, "action": "submit", "choice": "E"})
            self.assertEqual(bad.status_code, 422)
            self.assertFalse(c.get("/profile").json()["history"])
            self.assertTrue(
                c.post("/action", json={"id": sid, "action": "submit", "choice": "C"}).json()["result"]
            )
            self.assertEqual(c.post("/erase").status_code, 200)
            self.assertEqual(c.get("/profile").status_code, 401)


if __name__ == "__main__":
    unittest.main()
