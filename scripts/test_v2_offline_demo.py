"""Offline FastAPI-to-tutor acceptance with controlled model responses."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from contextlib import asynccontextmanager

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from src.api import main as api
from src.rag.generator import Generator


@asynccontextmanager
async def no_startup(_):
    yield


def fixture(steps, next_question=""):
    return json.dumps(dict(steps=steps, next_question=next_question), ensure_ascii=False)


class OfflineDemo(unittest.TestCase):
    def setUp(self):
        self.tutor = Generator.__new__(Generator)
        self.tutor.retriever = Mock()
        self.tutor.retriever.search.return_value = [{
            "id": "fixture-derivative", "type": "knowledge", "source": "合成：导数与切线",
            "text": "导数等于函数图像在该点的切线斜率。",
        }]
        self.tutor.sympy_tool = None
        self.tutor._chat = Mock()
        self.addCleanup(patch.stopall)
        patch.object(api.app.router, "lifespan_context", no_startup).start()
        patch.object(api, "generator", self.tutor).start()
        self.client = self.enterContext(TestClient(api.app))

    def ask(self, q, level=1, history=(), teaching="stepwise"):
        reply = self.client.post("/api/chat/guided", json={
            "query": q, "level": level, "history": list(history),
            "teaching": teaching, "retrieval": "hybrid",
        })
        self.assertEqual(reply.status_code, 200)
        self.assertNotIn("生成失败", reply.json()["answer"])
        return reply.json()

    def test_served_html_and_original_demo_request(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn('/api/chat/guided', page.text)
        self.tutor._chat.return_value = fixture([], "你能从切线的倾斜程度想到哪个量吗？")
        self.assertEqual(self.ask("导数的几何意义是什么？")["steps"], [])

    def test_same_problem_after_five_turns_and_first_misconception(self):
        opening = "已知曲线 y=x²+2x，求 x=2 处的切线斜率。"
        history = [{"role": "user", "content": opening}]
        for j in range(4):
            history.extend([{"role":"assistant","content":f"继续检查第 {j} 步。"},
                            {"role":"user","content":f"我已整理步骤 {j}。"}])
        question = "我算出 y(2)=8，所以切线斜率就是 8 吗？"
        self.tutor._chat.side_effect = ["切线斜率要计算导数。",
            fixture([{"text":"你算的是函数值；切线斜率要用该点的导数。",
                      "evidence_ids":["fixture-derivative","made-up-id"]}], "你先能写出导函数吗？")]
        self.ask(question, 2, history, "v1")
        v1_prompt = self.tutor._chat.call_args.args[1]
        improved = self.ask(question, 2, history)
        self.assertNotIn(opening, v1_prompt)
        self.assertIn(opening, self.tutor._chat.call_args.args[1])
        self.assertIn(opening, self.tutor.retriever.search.call_args.args[0])
        self.assertEqual(improved["steps"][0]["evidence_ids"], ["fixture-derivative"])
        self.assertEqual(improved["unresolved_evidence_ids"], ["made-up-id"])
        self.assertEqual(improved["citations"][0]["snippet"], "")
        self.assertNotIn("=6", improved["answer"])

    def test_ask_for_prior_then_continue_when_supplied(self):
        opening = "已知混装袋含红来源和蓝来源，残次率分别为 1/5、1/10，抽到残次，求来自红来源的概率。"
        extra = "两种来源的件数比是 1:3，现在可以算了吗？"
        question = "两种来源各有多少件，或占比是多少？"
        math = [{"text": "后验概率为 (1/4×1/5)/(1/4×1/5+3/4×1/10)=2/5。",
                 "evidence_ids": []}]
        self.tutor._chat.side_effect = [fixture([],question), fixture(math)]
        self.assertEqual(self.ask(opening,3)["next_question"], question)
        reply = self.ask(extra,3,[{"role":"user","content":opening},{"role":"assistant","content":question}])
        self.assertIn(r"\frac{2}{5}", reply["answer"])
        self.assertIn(opening, self.tutor._chat.call_args.args[1])

    def test_large_synthetic_message_reaches_model_boundary_without_local_truncation(self):
        front, center, end = "开头条件：甲=17。", "中部条件：乙=83。", "末尾条件：丙=209。"
        filler = "合成讲义行，供测试传输，不是数学题。\n" * 5500
        text = front+filler+center+filler+end
        self.assertGreater(len(text), 100000)
        self.tutor._chat.return_value = fixture([], "你能先比较三项条件吗？")
        self.ask(text)
        actual = self.tutor._chat.call_args.args[1]
        self.assertTrue(actual.endswith(text))


if __name__ == "__main__":
    unittest.main(verbosity=2)
