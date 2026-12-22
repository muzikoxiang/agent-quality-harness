import json
import threading
import unittest
from fastapi.testclient import TestClient
from evaluate import final, cases
from server import create_app

GROWTH = next(c.query for c in cases() if c.id=="growth")
SEARCH = next(c.query for c in cases() if c.id=="retrieval")

class ServerTests(unittest.TestCase):
    def test_query_and_metrics(self):
        with TestClient(create_app(mode="demo")) as client:
            self.assertEqual(client.get("/health").json()["mode"],"demo")
            response=client.post("/query",json={"query":GROWTH})
            self.assertEqual(response.status_code,200)
            body=response.json()
            self.assertEqual(body["result"]["values"],{"growth_rate":25})
            self.assertTrue(body["request_id"])
            m=client.get("/metrics").json()
            self.assertEqual(m["accepted"],1)
            self.assertEqual(m["completed"],1)
            self.assertEqual(m["active"],0)
            self.assertEqual(m["tool_calls"],3)

    def test_retrieval_tool_reached_via_http(self):
        with TestClient(create_app(mode="demo")) as client:
            body=client.post("/query",json={"query":SEARCH}).json()["result"]
            self.assertEqual(body["status"],"ok")
            self.assertEqual(body["citations"],["BC-2025"])
            self.assertEqual(body["trace"][0]["name"],"search_reports")
            self.assertEqual(body["trace"][0]["result"]["hits"][0]["id"],"BC-2025")

    def test_validation(self):
        with TestClient(create_app(mode="demo")) as client:
            for payload in ({"query":"  "},{"query":"x"*1025},{"query":"x","mode":"live"},{}):
                self.assertEqual(client.post("/query",json=payload).status_code,422)

    def test_sse_events(self):
        with TestClient(create_app(mode="demo")) as client:
            with client.stream("POST","/query/stream",json={"query":GROWTH}) as response:
                self.assertEqual(response.status_code,200)
                self.assertIn("text/event-stream",response.headers["content-type"])
                lines=list(response.iter_lines())
            kinds=[line[7:] for line in lines if line.startswith("event: ")]
            payloads=[json.loads(line[6:]) for line in lines if line.startswith("data: ")]
            self.assertEqual(kinds[0],"accepted")
            self.assertEqual(kinds[-1],"result")
            self.assertEqual(kinds.count("model_start"),4)
            self.assertEqual(kinds.count("tool"),3)
            self.assertEqual(payloads[0]["request_id"],payloads[-1]["request_id"])
            self.assertEqual(payloads[-1]["result"]["values"]["growth_rate"],25)

    def test_overload_and_nonblocking_event_loop(self):
        started=threading.Event()
        release=threading.Event()
        class BlockingModel:
            def complete(self,messages,tools):
                started.set()
                if not release.wait(5):
                    raise TimeoutError()
                return final(status="error")
        with TestClient(create_app(mode="demo",max_inflight=1,
                                   model_factory=lambda _:BlockingModel())) as client:
            answers=[]
            t=threading.Thread(target=lambda:answers.append(client.post("/query",json={"query":"block"})))
            t.start()
            try:
                self.assertTrue(started.wait(3))
                self.assertEqual(client.get("/health").status_code,200)
                overloaded=client.post("/query",json={"query":"second"})
                self.assertEqual(overloaded.status_code,429)
                self.assertEqual(overloaded.headers["retry-after"],"1")
                self.assertEqual(client.get("/metrics").json()["active"],1)
            finally:
                release.set()
                t.join(5)
            self.assertEqual(answers[0].status_code,200)
            self.assertEqual(client.get("/metrics").json()["active"],0)
            self.assertEqual(client.get("/metrics").json()["rejected"],1)
            self.assertEqual(client.post("/query",json={"query":"again"}).status_code,200)

    def test_demo_unknown_query_is_explicit(self):
        with TestClient(create_app(mode="demo")) as client:
            r=client.post("/query",json={"query":"未收录的示例问题"}).json()["result"]
            self.assertEqual(r["status"],"error")
            self.assertIn("离线演示",r["answer"])

if __name__=="__main__":
    unittest.main()
