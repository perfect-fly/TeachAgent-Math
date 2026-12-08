import unittest

from eval_retrieval_fusion_gate import apply_gate


class RetrievalFusionGateTest(unittest.TestCase):
    def setUp(self):
        self.baseline = [f"doc-{i:06d}" for i in range(10)]
        self.scores = dict(zip(self.baseline, range(10, 0, -1), strict=True))

    def test_candidate_at_required_margin_does_not_displace_baseline(self):
        self.scores["deep"] = 4.0
        ranked, decisions = apply_gate(self.baseline, ["deep"], self.scores, margin=1.0)
        self.assertEqual(ranked, self.baseline)
        self.assertEqual(decisions[0]["difference"], 1.0)
        self.assertFalse(decisions[0]["accepted"])

    def test_second_proposal_must_clear_updated_cutoff(self):
        self.scores.update({"deep-1": 4.5, "deep-2": 4.2})
        ranked, decisions = apply_gate(self.baseline, ["deep-2", "deep-1"], self.scores, margin=1.0)
        self.assertEqual(ranked, self.baseline[:6] + ["deep-1"] + self.baseline[6:9])
        self.assertEqual(decisions[0]["displaced_id"], self.baseline[-1])
        self.assertEqual(decisions[1]["cutoff_id"], self.baseline[6])
        self.assertFalse(decisions[1]["accepted"])
