import sys
import unittest
from unittest.mock import Mock

from independent_eval_data import ROOT

sys.path.insert(0, str(ROOT))

from src.rag.exam_lookup import exam_references, find_exam_documents
from src.rag.retriever import Retriever


def document(doc_id, year, exam, qno, text, source="exam.md"):
    return doc_id, text, {"type": "question", "year": year, "exam": exam, "qno": qno, "source": source}


def collection(*documents):
    result = Mock()
    result.get.return_value = {"ids": [row[0] for row in documents], "documents": [row[1] for row in documents],
                               "metadatas": [row[2] for row in documents]}
    return result


class ExamLookupTest(unittest.TestCase):
    def test_resolves_year_paper_question_and_track_in_requested_order(self):
        query = "A 取 2015 年全国卷Ⅱ文科第 5 题；B 用 2013 年重庆文科卷第 13 题。"
        refs = exam_references(query)
        indexed = collection(document("B", "2013", "重庆卷", "13", "乙原题", "重庆文_含解析.md"),
                             document("wrong-track", "2015", "全国2理", "5", "另一道题"),
                             document("A", "2015", "全国2文", "5", "甲原题"),
                             document("wrong-year", "2014", "全国2文", "5", "另一道题"))
        actual = find_exam_documents(indexed, refs)
        self.assertEqual([chunk["id"] for chunk in actual], ["A", "B"])
        self.assertEqual([chunk["exam_matches"] for chunk in actual], [[ref.label] for ref in refs])

    def test_duplicates_can_resolve_but_different_stems_require_track(self):
        refs = exam_references("取 2017 年北京卷第2题。")
        left = document("A", "2017", "北京卷", "2", r"【题目】求 $1+\mathrm{i}$【解析】甲", "北京文_含解析.md")
        right = document("B", "2017", "北京卷", "2", "【题目】求 $1+i$【解析】乙", "北京理_含解析.md")
        self.assertEqual([chunk["id"] for chunk in find_exam_documents(collection(right, left), refs)], ["A"])
        different = document("B", "2017", "北京卷", "2", "【题目】求 $2+i$", "北京理_含解析.md")
        self.assertEqual(find_exam_documents(collection(left, different), refs), [])

    def test_missing_reference_does_not_fall_back_to_similarity_search(self):
        retriever = Retriever.__new__(Retriever)
        retriever.col = collection(document("A", "2015", "全国2文", "13", "甲原题"),
                                   document("similar", "2015", "北京文", "24", "近似题"))
        retriever.model = Mock()
        query = "A 取 2015 年全国二卷文科第13题，B 取 2015 年北京文科卷第25题。"
        results = retriever.search(query, strategy="hybrid")
        self.assertEqual([row["id"] for row in results], ["A"])
        retriever.model.encode.assert_not_called()

    def test_question_number_requires_an_exam_label(self):
        self.assertEqual(exam_references("2015 年作业第13题，求 x。"), ())


if __name__ == "__main__":
    unittest.main()
