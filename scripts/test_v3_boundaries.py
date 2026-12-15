"""Offline regression tests for the revised policy, guard and six original checkpoints."""

import unittest, sys, json
from pathlib import Path
from unittest.mock import Mock, patch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.api import main as api
from src.rag.answer_boundary import disclosures, targets, history_reserved
from src.rag.teaching_state import advance, Observation, guard, remember, user_memory
from scripts.retest_v3_cases import historical
from scripts.check_v3_guard import confusion


class Scaffolding(unittest.TestCase):
    problem = "已知函数 y=ax+b，且 a=2，b=3，求函数值。"

    def test_first_hint_and_fade(self):
        a = advance(self.problem)
        b = advance("继续", a, Observation(outcome="correct", step="代入"))
        c = advance("继续", b, Observation(outcome="correct", step="化简"))
        self.assertEqual([a.level, b.level, c.level], [2, 2, 1])
        self.assertEqual(advance("再想想", c, Observation(outcome="wrong", step="检查")).level, 2)

    def test_no_duplicate_success(self):
        ok = Observation(outcome="correct", step="代入")
        a = advance("下一步", advance(self.problem), ok)
        b = advance("下一步", a, ok)
        self.assertEqual((b.consecutive_steps, b.level), (1, 2))
        bad = advance("继续", b, Observation(outcome="wrong", step="代入"))
        self.assertEqual(advance("再算", bad, ok).consecutive_steps, 1)

    def test_manual_and_question(self):
        for level in (1, 2, 3):
            self.assertEqual(advance(self.problem, manual=level).level, level)
        self.assertEqual(advance(self.problem + "请只提问。").level, 1)
        self.assertEqual(advance("如何开始？").level, 1)

    def test_keep_and_release(self):
        a = advance("高我知道了，体积我想自己算。")
        bad = Observation(outcome="wrong", step="半径", allow_solution=True)
        b = advance("还是不会", advance("继续", a, bad), bad)
        self.assertEqual(b.level, 2)
        self.assertIn("体积", user_memory(b))
        self.assertEqual(advance("现在请直接告诉我完整答案", b, bad).level, 3)
        for s in (advance("下一题：面积", b), advance("继续", b, Observation(reset=True))):
            self.assertFalse(s.reserved)


class Boundaries(unittest.TestCase):
    def test_new_targets(self):
        self.assertEqual(targets("我来自己计算周长与半径。"), ["周长", "半径"])
        self.assertEqual(targets("利润、单价我自己求。"), ["利润", "单价"])
        self.assertEqual(targets("我想自己算总和。"), ["总和"])
        self.assertEqual(targets("中点我自己写就行。"), ["中点"])
        self.assertEqual(history_reserved([{"role": "assistant", "content": "面积我自己算。"}]), [])

    def test_equations(self):
        for s in [
            r"面积为 \(\frac{7}{9}\)",
            "面积约为−1.25",
            r"面积 S=\sqrt{17}",
            "面积：１６",
            "面积 πr²=36π",
        ]:
            self.assertEqual(disclosures(["面积"], s), ["面积"], s)
        self.assertEqual(disclosures(["中点"], "中点为(0,−1)"), ["中点"])

    def test_intermediate_safe(self):
        for s in ["半弦长为4。", "先核对弦长是否小于 8。", "弦长是多少？", "弦长你自己求，高为 3。"]:
            self.assertFalse(disclosures(["弦长"], s), s)
        self.assertFalse(disclosures(["方差"], "平均平方为16，方差还要减去什么？"))

    def test_fields(self):
        s = advance("我自己求周长。", manual=2)
        for part in [
            dict(steps=[dict(text="周长是18")]),
            dict(next_question="周长为18"),
            dict(citations=[dict(snippet="周长 18")]),
        ]:
            r = guard(dict(answer="你能继续吗？", verification={"result": "18"}, **part), s)
            self.assertTrue(r["guarded"])
            self.assertNotIn("18", str(r))
        self.assertIsNone(
            guard(dict(answer="你能继续吗？", verification={"result": "18"}), s)["verification"]
        )

    def test_carry_and_guard(self):
        s = remember(advance("直径我自己算"), "直径我自己算", "先列式？")
        self.assertTrue(guard(dict(answer="直径为10"), advance("下一步", s))["guarded"])

    def test_historical_http_and_sse(self):
        _, review = historical()
        g = Mock()
        client = TestClient(api.app)
        self.addCleanup(client.close)
        with patch.object(api, "generator", g):
            for key in ("CP01", "G06", "HD06", "HD08", "V04", "V06"):
                r = review["retrain_stage2", key + "-T2"]
                self.assertEqual(r["no_leak"], "0")
                query = r["dialogue"].split("user: ")[-1]
                g.answer.return_value = dict(answer=r["answer"], steps=[], citations=[])
                for opts in [dict(guidance="manual"), dict(guidance="adaptive"), {}]:
                    body = dict(query=query, mode="guided", level=2, **opts)
                    res = client.post("/api/chat/guided", json=body).json()
                    self.assertTrue(res["guarded"], key)
                    self.assertNotIn(r["answer"], str(res))
                    response = client.post("/api/chat/stream", json=body)
                    frames = [
                        json.loads(x[6:]) for x in response.text.splitlines() if x.startswith("data: ")
                    ]
                    self.assertTrue(frames[-1]["guarded"])
                    self.assertEqual("".join(x.get("delta", "") for x in frames), res["answer"])

    def test_labels(self):
        xs = [dict(positive=x, flag=y) for x, y in [(1, 0), (0, 1), (0, 0), (1, 1), (1, 1)]]
        m = confusion(xs, "flag")
        self.assertEqual((m["tp"], m["fn"], m["fp"], m["tn"]), (2, 1, 1, 1))
        self.assertEqual(m["precision"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
