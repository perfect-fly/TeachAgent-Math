"""Regression checks for independent evaluation without models or credentials."""

import unittest

from analyze_ablation import summarize
from eval_ablation import final_option, question_text
from independent_eval_data import nearest_matches


class IndependentEvaluationTest(unittest.TestCase):
    def test_per_question_pairing_uses_ids(self):
        def result(qid, gold, ok):
            return {"question_id": qid, "gold": gold, "ok": ok, "status": "scored"}

        details = {
            "base": [result("q1", "A", False), result("q2", "B", True)],
            "rag": [result("q2", "B", False), result("q1", "A", True)],
        }
        summary = summarize(details, ["q1", "q2", "q3"])
        self.assertEqual(summary["rescue_question_ids"], ["q1"])
        self.assertEqual(summary["harm_question_ids"], ["q2"])
        self.assertEqual(summary["unrecorded_question_ids"], ["q3"])

    def test_missing_ids_and_wrong_gold_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "lacks question IDs"):
            summarize({"base": [{"gold": "A"}], "rag": []}, ["q"])
        base = {"question_id": "q", "gold": "A"}
        rag = {"question_id": "q", "gold": "B"}
        with self.assertRaisesRegex(ValueError, "Mismatched gold"):
            summarize({"base": [base], "rag": [rag]}, ["q"])

    def test_service_errors_are_excluded_from_both_arms(self):
        error = {"question_id": "q1", "gold": "A", "ok": False, "status": "error"}
        missed = {"question_id": "q2", "gold": "B", "ok": False, "status": "unparsed"}
        details = {
            "base": [error, missed],
            "rag": [{**error, "ok": True, "status": "scored"}, missed],
        }
        summary = summarize(details, ["q1", "q2"])
        self.assertEqual(summary["excluded_error_question_ids"], ["q1"])
        self.assertEqual(summary["runs"]["rag"]["accuracy_on_comparable_pairs"], 0)
        self.assertEqual(summary["runs"]["base"]["unparsed_on_comparable_pairs"], 1)

    def test_missing_and_conflicting_final_answers_do_not_score(self):
        self.assertEqual(final_option("先排除 A。\n**最终答案：C**"), "C")
        self.assertIsNone(final_option("先排除 A，也可以考虑 B。"))
        self.assertIsNone(final_option("最终答案：\nA. 不确定"))
        self.assertIsNone(final_option("最终答案：B\n最终答案：未知"))

    def test_audit_rejects_original_and_numeric_variant(self):
        doc = {"type": "question", "question": "水池中有5升液体，每次倒入2升，求两次后的容量。 A.5 B.9 C.7 D.12"}
        exact = {"id": "q1", "stem": "水池中有5升液体，每次倒入2升，求两次后的容量。"}
        variant = {"id": "q2", "stem": "水池中有8升液体，每次倒入3升，求两次后的容量。"}
        new = {"id": "q3", "stem": "设椭圆焦距为六，已知其长轴长度，求离心率。"}
        results = nearest_matches([exact, variant, new], [doc])
        self.assertEqual([row["accepted"] for row in results], [False, False, True])
        self.assertEqual(results[0]["nearest"][0]["kind"], "exact")
        self.assertEqual(results[1]["nearest"][0]["kind"], "numeric_variant")

    def test_only_question_and_options_are_sent(self):
        item = {
            "id": "private-id",
            "stem": "求值。",
            "choices": {letter: str(i) for i, letter in enumerate("ABCD")},
            "answer": "A",
            "explanation": "gold-explanation",
        }
        self.assertEqual(question_text(item), "求值。\n\nA. 0\nB. 1\nC. 2\nD. 3")


if __name__ == "__main__":
    unittest.main()
