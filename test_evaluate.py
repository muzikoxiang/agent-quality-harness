import unittest
from dataclasses import replace
from evaluate import ScriptedModel, cases, evaluate, final, call, report
from harness import REPORTS
from retrieval import LexicalIndex, documents_from_reports

class EvaluatorTests(unittest.TestCase):
    def test_wrong_answer_fails(self):
        c = cases()[0]
        incorrect = c.replies[:-1] + [final({"revenue": 999}, ["BC-2025"])]
        self.assertFalse(evaluate(c, ScriptedModel(incorrect))["pass"])

    def test_wrong_tool_result_fails_even_with_scripted_correct_answer(self):
        c = cases()[0]
        record = REPORTS[("北辰科技", 2025)]
        prior = record["revenue"]
        try:
            record["revenue"] = "999"
            self.assertFalse(evaluate(c, ScriptedModel(c.replies))["checks"]["tool_results"])
        finally:
            record["revenue"] = prior

    def test_equivalent_lookup_routes_both_pass(self):
        c = next(c for c in cases() if c.id == "lookup_route")
        search = call("search_reports", {"query":"北辰科技2025年营收",
                    "company":"北辰科技","year":2025,"top_k":1})
        for lookup in (report(), search):
            with self.subTest(tool=lookup["tool_calls"][0]["function"]["name"]):
                result = evaluate(c, ScriptedModel([lookup, final({"revenue":125}, ["BC-2025"])]))
                self.assertTrue(result["pass"], result["checks"])

    def test_explicit_retrieval_rejects_exact_lookup_only(self):
        c = next(c for c in cases() if c.id == "retrieval")
        result = evaluate(c, ScriptedModel([report(), final({"revenue":125}, ["BC-2025"])]))
        self.assertTrue(result["checks"]["values"])
        self.assertTrue(result["checks"]["citations"])
        self.assertFalse(result["checks"]["required_tools"])
        self.assertFalse(result["pass"])

    def test_explicit_retrieval_rejects_wrong_hit_even_if_exact_lookup_answers(self):
        c = next(c for c in cases() if c.id == "retrieval")
        wrong = call("search_reports", {"query":"远帆科技营收","company":"远帆科技",
                    "year":2025,"top_k":1})
        result = evaluate(c, ScriptedModel([wrong, report(ident="call_2"),
                                          final({"revenue":125}, ["BC-2025"])]))
        self.assertTrue(result["checks"]["required_tools"])
        self.assertTrue(result["checks"]["values"])
        self.assertFalse(result["checks"]["tool_results"])
        self.assertFalse(result["pass"])

    def test_growth_mixed_lookup_routes(self):
        c = next(c for c in cases() if c.id == "growth")
        search = call("search_reports", {"query":"北辰科技2024年营收",
                     "company":"北辰科技","year":2024,"top_k":1})
        model = ScriptedModel([search, report(ident="call_2"),
                               call("growth_rate", {"previous_id":"BC-2024","current_id":"BC-2025"},"call_3"),
                               final({"growth_rate":25}, ["BC-2024","BC-2025"])])
        result = evaluate(c, model)
        self.assertTrue(result["pass"], result["checks"])

    def test_full_index_case_uses_injected_backend(self):
        class TrackingIndex(LexicalIndex):
            name = "test_tracking_lexical"
            def __init__(self, docs):
                super().__init__(docs)
                self.calls = []
            def search(self, **kwargs):
                self.calls.append(kwargs)
                return super().search(**kwargs)
        index = TrackingIndex(documents_from_reports(REPORTS))
        c = next(c for c in cases() if c.id == "retrieval_full_index")
        result = evaluate(c, ScriptedModel(c.replies), index=index)
        self.assertTrue(result["pass"], result["checks"])
        self.assertEqual(len(index.calls), 1)
        self.assertEqual(index.calls[0]["company"], "")
        self.assertEqual(index.calls[0]["year"], 0)
        trace = result["actual"]["trace"][0]["result"]
        self.assertEqual(trace["backend"], index.name)
        self.assertEqual(trace["search_scope"], "all")

    def test_full_index_rejects_filtered_search(self):
        c = next(c for c in cases() if c.id == "retrieval_full_index")
        filtered = call("search_reports", {"query":"北辰科技2025年营收",
                        "company":"北辰科技","year":2025,"top_k":1})
        result = evaluate(c, ScriptedModel([filtered, final({"revenue":125}, ["BC-2025"])]))
        self.assertTrue(result["checks"]["values"])
        self.assertFalse(result["checks"]["tool_results"])
        self.assertFalse(result["pass"])

if __name__ == "__main__":
    unittest.main()
