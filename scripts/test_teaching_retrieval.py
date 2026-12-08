import json
import sys
import unittest
from contextlib import asynccontextmanager
from unittest.mock import patch

from fastapi.testclient import TestClient

from independent_eval_data import ROOT

sys.path.insert(0, str(ROOT))

from src.api import main as api
from src.rag.generator import Generator
from src.rag.hybrid import reciprocal_rank_fusion, rerank_with_backfill


class StubRetriever:
    def search(self, query, top_k=None, *, strategy="v1"):
        ids = ["doc-000001", "doc-000002"] if strategy == "v1" else ["doc-000003"]
        return [{"id": doc, "source": "例题", "type": "question", "text": "推导"} for doc in ids]


class StubGenerator(Generator):
    def __init__(self, retriever):
        self.retriever = retriever
        self.sympy_tool = None

    def _chat(self, system, user):
        self.last_system = system
        self.last_user = user
        return "第一步 [证据: doc-000003]。第二步 [证据：doc-999999]。再看 [证据: doc-000003]。"


class TeachingRetrievalTest(unittest.TestCase):
    def setUp(self):
        @asynccontextmanager
        async def stub_lifespan(app):
            yield

        retriever = StubRetriever()
        self.generator = StubGenerator(retriever)
        self.enterContext(patch.multiple(api, retriever=retriever, generator=self.generator))
        self.enterContext(patch.object(api.app.router, "lifespan_context", stub_lifespan))
        self.client = self.enterContext(TestClient(api.app))

    def test_legacy_chat_preserves_original_reference_contract(self):
        response = self.client.post("/api/chat", json={"query": "求解"}).json()
        self.assertEqual(len(response["citations"]), 2)
        self.assertNotIn("retrieved_evidence_ids", response)
        self.assertNotIn("id", response["citations"][0])
        self.assertNotIn("证据 ID", self.generator.last_user)
        self.assertIn("[来源:", self.generator.last_system)

    def test_both_teaching_choices_share_prompt_and_filter_citations(self):
        base = self.client.post("/api/chat", json={"query": "求解", "retrieval": "v1"}).json()
        base_system = self.generator.last_system
        updated = self.client.post("/api/chat", json={"query": "求解", "retrieval": "hybrid"}).json()
        self.assertEqual(self.generator.last_system, base_system)
        self.assertEqual(base["retrieved_evidence_ids"], ["doc-000001", "doc-000002"])
        self.assertEqual(updated["retrieved_evidence_ids"], ["doc-000003"])
        self.assertIn("证据 ID：doc-000003", self.generator.last_user)
        self.assertEqual([entry["id"] for entry in updated["citations"]], ["doc-000003"])
        self.assertEqual(updated["unresolved_evidence_ids"], ["doc-999999"])

    def test_guided_stream_and_search_pass_through_retrieval_choice(self):
        body = {"query": "提示", "retrieval": "hybrid", "mode": "guided", "level": 2}
        guided = self.client.post("/api/chat/guided", json=body).json()
        self.assertEqual(guided["level"], 2)
        self.assertIn("当前引导级别：2", self.generator.last_system)
        stream = self.client.post("/api/chat/stream", json=body)
        last_event = json.loads(stream.text.strip().splitlines()[-1].removeprefix("data: "))
        self.assertEqual(last_event["citations"], guided["citations"])
        self.assertEqual(last_event["retrieved_evidence_ids"], ["doc-000003"])
        search = self.client.post("/api/search", json=body).json()
        self.assertEqual(search["chunks"][0]["id"], "doc-000003")

    def test_fusion_and_backfill_preserve_the_validated_rules(self):
        self.assertEqual(reciprocal_rank_fusion(["a", "b"], ["c", "b"]), ["b", "a", "c"])
        window = [f"doc-{i}" for i in range(10)]
        scores = {doc: 10 - i for i, doc in enumerate(window)}
        scores.update({"eligible": 4.5, "below_cutoff": 4.2})
        self.assertEqual(rerank_with_backfill(window, ["below_cutoff", "eligible"], scores),
                         window[:6] + ["eligible"] + window[6:9])
