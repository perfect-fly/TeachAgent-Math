import unittest

from eval_independent_retrieval import reciprocal_rank_fusion
from eval_retrieval_followup import candidate_ranking, normalized_notation, reranker_text


class RetrievalFollowupTest(unittest.TestCase):
    def test_latex_and_unicode_keep_the_same_inequality_and_exponents(self):
        plain = normalized_notation("p²≤−3，a₁≥1/2")
        latex = normalized_notation(r"$p^{2}\leqslant-3$，$a_{1}\geq\dfrac{1}{2}$")
        self.assertEqual("".join(plain.split()), "p^2<=-3,a1>=1/2")
        self.assertEqual("".join(plain.split()), "".join(latex.split()))

    def test_lane_reserve_places_both_lanes_in_the_rerank_window(self):
        dense = [f"doc-{i:06d}" for i in range(30)]
        sparse = list(reversed(dense))
        self.assertEqual(candidate_ranking(dense, sparse, 0), reciprocal_rank_fusion((dense, sparse)))

        fused = candidate_ranking(dense, sparse, 3)
        self.assertEqual(len(fused), 20)
        self.assertEqual(len(set(fused)), 20)
        self.assertTrue(set(dense[:3] + sparse[:3]).issubset(fused[:10]))

    def test_solution_excerpt_falls_back_when_no_solution_is_present(self):
        stem = "【题目】题干"
        self.assertEqual(reranker_text(f"{stem}【解析】关键步骤", True), f"{stem}\n【解析】关键步骤")
        self.assertEqual(reranker_text("知识条目", True), "知识条目")
