import json
import unittest
from harness import REPORTS, Tools, ToolError, run
from retrieval import LexicalIndex, documents_from_reports
from evaluate_retrieval import evaluate
from evaluate import ScriptedModel, call, final, report

class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.index=LexicalIndex(documents_from_reports(REPORTS))

    def test_labeled_gate(self):
        result=evaluate(self.index)
        self.assertEqual(result["passed"],result["total"])
        self.assertEqual(result["recall@3"],1)

    def test_metadata_filter_does_not_leak(self):
        for doc, _ in self.index.search("北辰科技2024营收",company="北辰科技",year=2025):
            self.assertEqual(doc.id,"BC-2025")
        self.assertEqual(self.index.search("北辰科技",company="北辰科技",year=2030),[])

    def test_tool_parameter_limit(self):
        with self.assertRaisesRegex(ToolError,"invalid_parameters"):
            Tools(self.index).call("search_reports",json.dumps(
                {"query":"营业收入","company":"","year":0,"top_k":11}))

    def test_search_then_calculate(self):
        model=ScriptedModel([
            call("search_reports",{"query":"北辰科技年报","company":"北辰科技","year":0,"top_k":2}),
            call("growth_rate",{"previous_id":"BC-2024","current_id":"BC-2025"},"call_2"),
            final({"growth_rate":25},["BC-2024","BC-2025"]),
        ])
        self.assertEqual(run(model,"比较营收",index=self.index).status,"ok")

    def test_cancel_before_next_model_call(self):
        cancelled=[False]
        def on_event(e):
            if e["event"]=="tool":
                cancelled[0]=True
        r=run(ScriptedModel([report(),final({"revenue":125},["BC-2025"])]),
              "test",on_event=on_event,cancelled=lambda:cancelled[0])
        self.assertEqual(r.status,"cancelled")
        self.assertEqual(r.model_calls,1)

if __name__=="__main__":
    unittest.main()
