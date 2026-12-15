"""Role boundaries and all historical leak-positive cases through HTTP and SSE."""

import sys, unittest, json
from pathlib import Path
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient
from src.api import main as api
from src.rag.teaching_state import advance, guard, Observation, TeachingState
from scripts.retest_v3_cases import historical


class GuardRegression(unittest.TestCase):
    def test_role_boundary(self):
        for t in ["学生回答：结果是八。", "学生继续：我已经得到解了。", "Student: here is my work"]:
            a = guard(dict(answer="你能说明依据吗？\n---\n" + t), TeachingState(level=2))
            self.assertTrue(a["guarded"])
            self.assertEqual(a["answer"], "你能说明依据吗？")

    def test_hint_not_spoofed_voice(self):
        for t in ["这名学生回答得对吗？", "学生人数怎样计算？", "你觉得这位同学的思路如何？"]:
            self.assertNotIn("guarded", guard(dict(answer=t), TeachingState(level=2)))

    def test_literal_goals(self):
        s = advance("求获奖概率。", manual=2)
        self.assertTrue(guard(dict(answer=r"获奖概率为 \(0.42\)。"), s)["guarded"])
        self.assertNotIn("guarded", guard(dict(answer="未获奖的概率为0.58。你怎么用补事件？"), s))
        self.assertTrue(guard(dict(answer="获奖概率为\n$$P(A)=1-P(B)=0.42$$"), s)["guarded"])

    def test_step_and_followup(self):
        for field in [dict(steps=[dict(text="学生：我算出来了")]), dict(next_question="学生回答：略")]:
            self.assertTrue(guard(dict(answer="继续", **field), TeachingState(level=1))["guarded"])
        self.assertNotIn("guarded", guard(dict(answer="对称轴是x=4"), advance("求对称轴。", manual=3)))

    def test_delayed_escalation(self):
        s = advance("已知函数 y=ax+b，且 a=2，b=3，求函数值。")
        obs = Observation(outcome="wrong", step="代入", allow_solution=True)
        a = advance("还不行", s, obs)
        b = advance("再试", a, obs)
        self.assertEqual([a.level, b.level, advance("再试", b, obs).level], [2, 2, 3])
        self.assertEqual(advance("请给完整解答", a, obs).level, 3)
        self.assertEqual(advance("不要给我答案", b, obs).level, 2)
        self.assertEqual(advance("继续", b, Observation(outcome="wrong", step="代入")).level, 2)

    def test_historical_leaks_http_stream_and_legacy(self):
        _, rr = historical()
        rows = [
            dict(arm=a, key=k)
            for (a, k), r in rr.items()
            if r["kind"] == "dialogue" and r["no_leak"] == "0"
        ]
        self.assertEqual(len(rows), 27)
        g = Mock()
        client = TestClient(api.app)
        self.addCleanup(client.close)
        with patch.object(api, "generator", g):
            for r in rows:
                row = rr[r["arm"], r["key"]]
                parts = row["dialogue"].split(" ⏎ ")
                raw = row["answer"]
                g.answer.return_value = dict(
                    answer=raw, steps=[], citations=[], verification=dict(result="secret")
                )
                query = parts[-1].removeprefix("user: ")
                body = dict(
                    level=2,
                    mode="guided",
                    query=query,
                    history=[dict(role="user", content=parts[0].removeprefix("user: "))],
                )
                for extra in [{}, {"guidance": "manual"}, {"guidance": "adaptive"}]:
                    res = client.post("/api/chat/guided", json={**body, **extra}).json()
                    self.assertTrue(res.get("guarded"), r["key"])
                    self.assertIsNone(res["verification"])
                    self.assertNotIn(raw, str(res))
                    stream = client.post("/api/chat/stream", json={**body, **extra})
                    frames = [
                        json.loads(x[6:]) for x in stream.text.splitlines() if x.startswith("data: ")
                    ]
                    self.assertTrue(frames[-1]["guarded"])
                    self.assertEqual("".join(x.get("delta", "") for x in frames), res["answer"])


if __name__ == "__main__":
    unittest.main()
