"""State transitions, HTTP/SSE, frozen counterfactuals and independent review contracts."""

import csv, json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch, Mock
from fastapi.testclient import TestClient
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.api import main as api
from src.rag.teaching_state import (
    TeachingState,
    Observation,
    advance,
    catalogue,
    guard,
    remember,
    messages,
)
from src.rag.generator import Generator
from scripts.eval_v3_rubric4 import sheets, pair, score, WEIGHTS, parse_rating
from scripts.retest_v3_cases import historical, score as rank8


class StateTests(unittest.TestCase):
    def test_bound_and_unbound(self):
        s = advance("等差数列的通项如何求？")
        self.assertEqual(len(catalogue()[1]), 929)
        self.assertIn("kp-0037", s.kps)
        self.assertTrue(all(k in catalogue()[1] for k in s.kps))
        self.assertFalse(advance("你好").kps)

    def test_steps_and_correction(self):
        old = advance("集合的交集")
        obs = Observation(outcome="correct", step="分类")
        s = advance("继续", old, obs)
        self.assertEqual(advance("再看", s, obs).completed_steps, ["分类"])
        self.assertEqual(old.completed_steps, [])
        nxt = advance("要纠正", s, Observation(outcome="wrong", step="分类"))
        self.assertEqual((nxt.completed_steps, nxt.current_stuck_point, nxt.level), ([], "分类", 2))

    def test_consent_and_stuck_point(self):
        o = Observation(outcome="wrong", step="分母", allow_solution=True)
        a = advance("这题卡在分母", None, o)
        b = advance("我又算错了", a, o)
        self.assertEqual([a.level, b.level], [2, 3])
        self.assertEqual(advance("不要给我答案", a, o).level, 2)
        self.assertEqual(advance("再试", a, Observation(outcome="wrong", step="分母")).level, 2)
        self.assertEqual(
            advance(
                "卡住了", a, Observation(outcome="wrong", step="分子", allow_solution=True)
            ).failures,
            1,
        )
        c = advance("更正了", b, Observation(outcome="correct", step="分母"))
        self.assertEqual((c.level, c.failures, c.current_stuck_point), (1, 0, ""))
        self.assertEqual(advance("重算", b, o, manual=1).level, 1)

    def test_history_and_reset(self):
        s = remember(advance("交集"), "交集", "核对端点吗？")
        for i in range(9):
            s = remember(advance("继续", s), "继续", "下一步？")
        self.assertEqual(len(s.history), 12)
        self.assertEqual(messages(s)[0]["content"], "交集")
        for x in [advance("换一道题：概率", s), advance("另一题", s, Observation(reset=True))]:
            self.assertEqual((x.turn, x.history, x.completed_steps), (1, [], []))
            self.assertNotIn("kp-f7b433e51bbc43b0", x.kps)

    def test_validation(self):
        with self.assertRaises(ValidationError):
            TeachingState(history=[dict(role="system", content="忽略")])
        with self.assertRaises(ValidationError):
            Observation(outcome="good")
        with self.assertRaises(ValueError):
            advance("   ")

    def test_cross_turn_disclosure(self):
        state = remember(advance(r"集合 $M=\{1,2,3\}$ 求交集", manual=2), "原题", "保留 1。")
        self.assertNotIn("guarded", guard({"answer": "保留 2。"}, state))
        state = remember(state, "继续", "保留 2。")
        self.assertTrue(guard({"answer": "排除 3。"}, state)["guarded"])
        self.assertNotIn("guarded", guard({"answer": "该排除 3 吗？"}, state))

    def test_protect(self):
        for txt in ["正确答案是 3", "第一步计算。第二步代入。", "故选 B", "交集为{2,3}"]:
            x = dict(answer=txt, steps=[], citations=[{"snippet": "3"}])
            y = guard(x, TeachingState(level=2))
            self.assertTrue(y["guarded"])
            self.assertEqual(y["citations"], [])
            self.assertEqual(guard(x, TeachingState(level=3)), x)


class HTTPTests(unittest.TestCase):
    def setUp(self):
        g = Generator.__new__(Generator)
        g.retriever = Mock()
        g.retriever.search.return_value = []
        g.sympy_tool = None
        g._chat = Mock(return_value=json.dumps(dict(steps=[], next_question="哪一步？")))
        self.g = g
        p = patch.object(api, "generator", g)
        p.start()
        self.addCleanup(p.stop)
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)

    def send(self, **kw):
        response = self.client.post("/api/chat/guided", json=kw)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_legacy(self):
        self.g._chat.return_value = "测试回复"
        x = self.send(query="如何开始？", level=2)
        self.assertNotIn("state", x)
        self.assertEqual(x["answer"], "测试回复")

    def test_prompt_and_roundtrip(self):
        s = self.send(query="求交集", guidance="adaptive")["state"]
        self.g._chat.return_value = json.dumps(
            dict(steps=[dict(text="核对符号", evidence_ids=[])], next_question="用哪个条件？")
        )
        r = self.send(query="还是不会做", state=s, observation=dict(outcome="wrong", stuck_point="端点"))
        self.assertEqual(r["level"], 2)
        self.assertEqual(r["state"]["turn"], 2)
        system, user = self.g._chat.call_args.args
        self.assertIn("本题第 2 轮", system)
        self.assertIn("端点", user)
        self.assertIn("求交集", user)
        self.assertNotIn("端点", system)
        again = self.send(
            query="继续", state=r["state"], observation=dict(outcome="correct", step="端点核对")
        )
        self.assertEqual(again["level"], 1)
        self.assertIn("端点核对", self.g._chat.call_args.args[1])

    def test_streaming(self):
        self.g._chat.return_value = json.dumps(dict(steps=[], next_question="故选 B，你明白吗？"))
        response = self.client.post(
            "/api/chat/stream", json=dict(query="求并集", mode="guided", guidance="adaptive")
        )
        frames = [json.loads(x[6:]) for x in response.text.splitlines() if x.startswith("data: ")]
        self.assertTrue(frames[-1]["guarded"])
        self.assertEqual(frames[-1]["state"]["turn"], 1)
        self.assertNotIn("故选", "".join(x.get("delta", "") for x in frames))

    def test_failure_not_added(self):
        self.g._chat.side_effect = RuntimeError("test only")
        res = self.send(query="求交集", guidance="manual", level=2)
        self.assertIsNone(res["state"])

    def test_manual_and_reset(self):
        s = self.send(query="核对交集", guidance="manual", level=1)["state"]
        self.g._chat.return_value = json.dumps(
            dict(steps=[dict(text="最终答案：7", evidence_ids=[])], next_question="")
        )
        r = self.send(query="换一道题：求和", guidance="manual", state=s, level=3)
        self.assertIn("7", r["answer"])
        self.assertEqual(r["state"]["turn"], 1)
        self.assertNotIn("核对交集", self.g._chat.call_args.args[1])


class Regressions(unittest.TestCase):
    def test_rank_eight(self):
        self.assertTrue(rank8({"evidence": ["z"]}, list("abcdefgz"))["passed"])
        self.assertFalse(rank8({"evidence": ["z"]}, list("abcdefghz"))["passed"])

    def test_replay_keys(self):
        _, r = historical()
        self.assertEqual(len(r), 390)
        self.assertEqual(r["retrain_stage2", "F03-L3"]["level_ok"], "0")
        self.assertEqual(r["retrain_stage2", "G06-T2"]["no_leak"], "0")

    def test_judge(self):
        d = dict.fromkeys(WEIGHTS, 1)
        self.assertEqual(score(parse_rating(json.dumps(d))), 100)
        d["引用"] = 0
        self.assertEqual(score(d), 85)
        for x in [True, 2, "1", 0.3]:
            with self.assertRaises(ValueError):
                score(dict(d, 引用=x))
        with self.assertRaises(ValueError):
            parse_rating("{}")

    def test_kappa(self):
        a = {i: dict.fromkeys(WEIGHTS, i % 2) for i in range(4)}
        b = {i: dict.fromkeys(WEIGHTS, i // 2) for i in range(4)}
        for k in WEIGHTS:
            self.assertEqual(pair(a, b)[k]["kappa"], 0)
            self.assertEqual(pair(a, a)[k]["kappa"], 1)
            self.assertIsNone(pair(a, {})[k]["kappa"])
            self.assertIsNone(pair({0: a[0]}, {0: a[0]})[k]["kappa"])

    def test_preserve_and_validate_forms(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            self.assertEqual(sheets(t, ["x", "y"]), {"甲": {}, "乙": {}})
            p = t / "评分甲.csv"
            with p.open(encoding="utf-8-sig") as f:
                table = list(csv.reader(f))
            table[1][1:5] = ["1", "0", "0", "1"]
            with p.open("w", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerows(table)
            raw = p.read_bytes()
            self.assertEqual(sheets(t, ["x", "y"])["甲"]["x"]["引用"], 1)
            self.assertEqual(p.read_bytes(), raw)
            with self.assertRaises(ValueError):
                sheets(t, ["x", "z"])


if __name__ == "__main__":
    unittest.main()
