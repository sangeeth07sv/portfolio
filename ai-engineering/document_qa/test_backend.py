import unittest

from document_qa.backend import Question, ask, evaluate_retrieval


class DocumentRetrievalTests(unittest.TestCase):
    def test_returns_matching_citation(self):
        result = ask(Question(text="password reset link"))
        self.assertEqual(result["sources"][0]["id"], "B")
        self.assertIn("[B]", result["answer"])

    def test_abstains_when_corpus_has_no_evidence(self):
        result = ask(Question(text="zebra xylophone"))
        self.assertEqual(result, {"answer": "Insufficient evidence.", "sources": []})

    def test_both_methods_report_held_out_metrics(self):
        results = evaluate_retrieval()
        self.assertEqual(set(results), {"keyword", "tfidf"})
        for result in results.values():
            self.assertGreater(len(result["questions"]), 0)
            self.assertLessEqual(result["mrr_at_3"], 1)
