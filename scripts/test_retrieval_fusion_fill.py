import unittest

from eval_retrieval_fusion_fill import fill_candidates


class RetrievalFusionFillTest(unittest.TestCase):
    def test_backfill_protects_prefix_and_admits_only_new_window_candidates(self):
        shallow = [f"doc-{i:06d}" for i in range(20)]
        deep = [shallow[8], "doc-000020", shallow[0], "doc-000021", shallow[6]]
        filled = fill_candidates(shallow, deep, keep=8)
        self.assertEqual(filled[:10], shallow[:8] + ["doc-000020", "doc-000021"])
        self.assertEqual(len(filled), len(shallow))
        self.assertEqual(len(set(filled)), len(shallow))

    def test_unused_slots_fall_back_to_original_candidates(self):
        shallow = [f"doc-{i:06d}" for i in range(20)]
        deep = shallow[:9] + ["doc-000020"]
        filled = fill_candidates(shallow, deep, keep=6)
        self.assertEqual(filled[:10], shallow[:6] + ["doc-000020"] + shallow[6:9])
        self.assertEqual(fill_candidates(shallow, shallow[:10], keep=6), shallow)
