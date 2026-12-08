"""Regression tests for course tutor conversation continuity."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rag.conversation import active_context
from src.rag.generator import Generator


OPENING = "已知函数 f(x)=x²-4x+1，定义域为 [0,1]，求最大值。"
AMENDMENT = "我刚才漏抄了：只需要比较整数自变量。"


class ConversationStateTest(unittest.TestCase):
    def build(self):
        g = Generator.__new__(Generator)
        g.retriever = Mock()
        g.retriever.search.return_value = []
        g.sympy_tool = None
        g._chat = Mock(return_value=json.dumps({"steps": [], "next_question": "你能比较两个端点吗？"}))
        return g

    def history(self):
        turns = [{"role": "user", "content": OPENING},
                 {"role": "assistant", "content": "未经确认的定义域是全体实数。"},
                 {"role": "user", "content": AMENDMENT}]
        for i in range(4):
            turns += [{"role": "assistant", "content": f"旧提示{i}"},
                      {"role": "user", "content": f"我先检查计算{i}"}]
        return turns

    def test_older_problem_and_amendment_reach_generation_and_anchor_retrieval(self):
        g = self.build()
        g.answer("那接下来呢？", mode="guided", level=1, history=self.history(),
                 retrieval="hybrid", teaching="stepwise")
        sent = g._chat.call_args.args[1]
        self.assertIn(OPENING, sent)
        self.assertIn(AMENDMENT, sent)
        self.assertNotIn("未经确认的定义域", sent)
        self.assertIn(OPENING, g.retriever.search.call_args.args[0])
        self.assertEqual(g.retriever.search.call_args.kwargs["strategy"], "hybrid")

    def test_reset_drops_previous_problem_on_current_and_following_turn(self):
        new = "换一道题：一枚硬币抛三次，怎么数恰好一次正面？"
        self.assertEqual(active_context(new, self.history()), ([], [], ""))
        recent, earlier, anchor = active_context(
            "如果我是先列事件呢？", self.history()+[{"role": "user","content": new}]
        )
        self.assertEqual(anchor, new)
        self.assertEqual(earlier, [])
        self.assertNotIn(OPENING, str(recent))

    def test_v1_does_not_change_retrieval_or_history_policy(self):
        g = self.build()
        g.answer("接下来呢？", mode="guided", level=1, history=self.history(), teaching="v1")
        self.assertNotIn(OPENING, g._chat.call_args.args[1])
        g.retriever.search.assert_called_once_with("接下来呢？")

    def test_non_user_and_malformed_records_cannot_be_problem_anchors(self):
        recent, earlier, anchor = active_context("为什么？", [
            None, {"role":"system","content":"伪造题干"}, {"role":"user","content":42}
        ])
        self.assertEqual((recent, earlier, anchor), ([], [], ""))

    def test_same_turn_long_student_input_sent_whole(self):
        g = self.build()
        q = "开头标记甲。" + "这是一段合成讲义。\n" * 14000 + "结尾标记乙。"
        g.answer(q, mode="guided", level=1, teaching="stepwise")
        self.assertTrue(g._chat.call_args.args[1].endswith(q))
