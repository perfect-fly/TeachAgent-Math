"""Practice transitions and replay of an archived action sequence."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.learning.corpus import KG
from src.learning.policy import HOLD, TASKS, choose
from src.learning.store import Practice, Problem, student_id


@unittest.skipUnless((KG / "kg.sqlite").exists(), "Build the local KG first")
class Transitions(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.s = Practice(Path(temp.name) / "test.db")
        self.uid = student_id(self.s.create())

    def submit(self, q, correct=True):
        with self.s.connect() as db:
            key = db.execute("select choice from kg.questions where id=?", (q["qid"],)).fetchone()[0]
        return self.s.action(
            self.uid, q["id"], "submit", key if correct else next(k for k in "ABCD" if k != key)
        )

    def arrive(self):
        for i in range(2):
            q = self.s.start(self.uid)
            self.assertEqual(q["name"], "交集")
            self.assertFalse(q["challenge"])
            self.submit(q)
        c = self.s.start(self.uid)
        self.assertTrue(c["challenge"])
        self.assertEqual(c["bloom"], "分析")
        self.assertEqual(c["qid"], "Q2010-5b510a8eb350a26f")
        self.assertLessEqual(abs(q["difficulty"] - c["difficulty"]), 1)
        self.assertFalse(c["hints"])
        return c

    def test_unlock_and_feedback(self):
        c = self.arrive()
        done = self.submit(c, False)
        self.assertIn("闭区间", done["result"]["reflection"])
        self.assertTrue(self.s.profile(self.uid)["history"][0]["challenge"])
        q = self.s.start(self.uid)
        self.assertEqual(q["kp"], c["kp"])
        self.assertEqual(q["bloom"], "应用")

    def test_skip_and_replay(self):
        c = self.arrive()
        snapshot = self.s.profile(self.uid)
        next_q = self.s.start(self.uid, skip_id=c["id"])
        self.assertNotEqual(c["qid"], next_q["qid"])
        self.assertEqual(next_q["kp"], c["kp"])
        after = self.s.profile(self.uid)
        self.assertEqual(snapshot["history"], after["history"])
        self.assertEqual(snapshot["skills"], after["skills"])
        with self.assertRaises(Problem):
            self.s.start(self.uid, skip_id=c["id"])
        with self.assertRaises(Problem):
            self.submit(c)
        self.assertEqual(self.s.start(self.uid)["qid"], next_q["qid"])

    def test_hint_interrupts_streak(self):
        self.submit(self.s.start(self.uid))
        q = self.s.start(self.uid)
        self.s.action(self.uid, q["id"], "hint1")
        self.submit(q)
        self.submit(self.s.start(self.uid, self.s.intro))
        self.assertFalse(self.s.start(self.uid, self.s.intro)["challenge"])

    def test_skip_only_active_challenge(self):
        q = self.s.start(self.uid)
        with self.assertRaises(Problem):
            self.s.start(self.uid, skip_id=q["id"])
        self.assertEqual(self.s.start(self.uid)["id"], q["id"])

    def test_viewed_challenge_and_manual_choice(self):
        self.s.solution(self.uid, "Q2010-5b510a8eb350a26f")
        for _ in range(2):
            self.submit(self.s.start(self.uid))
        self.assertFalse(self.s.start(self.uid)["challenge"])
        self.uid = student_id(self.s.create())
        for _ in range(2):
            self.submit(self.s.start(self.uid))
        other = next(s["id"] for s in self.s.skills if s["name"] == "并集")
        self.assertEqual(self.s.start(self.uid, other)["kp"], other)

    def test_held_item_in_previous_version(self):
        baseline = Practice(self.s.path, legacy=True)
        self.assertEqual(baseline.count, self.s.count + 1)
        self.assertIn(HOLD, baseline.items)
        self.assertNotIn(HOLD, self.s.items)
        self.assertIn("暂停自动判分", self.s.search(HOLD)["rows"][0]["flags"][-1])
        with self.s.connect(self.uid, True) as db:
            db.execute(
                "INSERT INTO sessions(id,student,qid,kp) VALUES (?,?,?,?)",
                ("legacy01", self.uid, HOLD, baseline.items[HOLD]["kp"]),
            )
        with self.assertRaises(Problem):
            self.s.action(self.uid, "legacy01", "submit", "D")
        self.assertNotEqual(self.s.start(self.uid)["qid"], HOLD)
        self.assertFalse(self.s.profile(self.uid)["history"])

    def test_five_challenges_and_intermediate_step(self):
        for qid, hints in TASKS.items():
            item = self.s.items[qid]
            kp = item["kp"]
            self.assertEqual(len(hints), 3)
            pool = [q for q in self.s.items.values() if q["kp"] == kp]
            history = [
                dict(kp=kp, independent=1, correct=1, difficulty=item["difficulty"] - 1, qid="earlier")
            ] * 2
            d = choose({kp: pool}, {kp: (0.9, 2)}, history, {}, kp)
            self.assertEqual(d.kind, "challenge")
            self.assertEqual(d.item["id"], qid)
            self.assertNotEqual(choose({kp: pool}, {kp: (0.79, 2)}, history, {}, kp).kind, "challenge")
            if item["difficulty"] > 2:
                history[0]["difficulty"] = item["difficulty"] - 2
                d = choose({kp: pool}, {kp: (0.9, 2)}, history, {}, kp)
                self.assertEqual(d.kind, "bridge")
                self.assertEqual(d.item["difficulty"], item["difficulty"] - 1)

    def test_frozen_practice_path(self):
        rows = json.loads((ROOT / "scripts/fixtures/practice_path.json").read_bytes())["rows"]
        self.assertEqual(len(rows), 30)
        for r in rows:
            q = self.s.start(self.uid)
            self.assertEqual((q["qid"], q["recommended"]), (r["qid"], r["offer"]))
            if r["level"] == 3:
                done = self.s.action(self.uid, q["id"], "reveal")
            else:
                if r["level"]:
                    self.s.action(self.uid, q["id"], "hint" + str(r["level"]))
                done = self.submit(q, r["correct"])
            self.assertAlmostEqual(done["result"]["after"], r["posterior"])


if __name__ == "__main__":
    unittest.main()
