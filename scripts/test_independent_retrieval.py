"""Check the evidence-ID scoring and retrieval-stage diagnostics."""

import unittest

from eval_independent_retrieval import best_rank, diagnostic, metrics, reciprocal_rank_fusion


class RetrievalEvaluationTest(unittest.TestCase):
    def test_best_rank_uses_any_labeled_evidence_id(self):
        self.assertEqual(best_rank(["d9", "d2", "d1"], {"d1", "d2"}), 2)
        self.assertIsNone(best_rank(["d9", "d8"], {"d1", "d2"}))

    def test_rrf_promotes_agreement(self):
        self.assertEqual(reciprocal_rank_fusion((["d1", "d2"], ["d3", "d2"])), ["d2", "d1", "d3"])

    def test_diagnostics_separate_candidate_and_fusion_failures(self):
        ranks = {"online_v1": [], "hybrid": ["d2"], "hybrid_rerank": ["d2"]}
        self.assertEqual(diagnostic({"d1"}, ranks, {"dense": ["d1"], "bm25": ["d2"]}), "fusion_dropped")
        self.assertEqual(diagnostic({"d1"}, ranks, {"dense": ["d8"], "bm25": ["d2"]}), "candidate_miss")
        self.assertEqual(diagnostic(set(), ranks, {"dense": [], "bm25": []}), "no_verified_evidence")

    def test_metrics_exclude_queries_without_verified_evidence(self):
        def row(rank, ids):
            return {"ranks": {"online_v1": rank}, "evidence_ids": ids, "latency_ms": {"online_v1": 2.0}}
        summary = metrics([row(1, ["d1"]), row(8, ["d6"]), row(None, [])], "online_v1")
        self.assertEqual(summary["rated_queries"], 2)
        self.assertEqual(summary["hit_at_5"], 1)
        self.assertEqual(summary["hit_at_8"], 2)
        self.assertEqual(summary["mrr_at_5"], 0.5)


if __name__ == "__main__":
    unittest.main()
