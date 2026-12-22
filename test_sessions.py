import json
from pathlib import Path
import tempfile
import threading
import unittest

from fastapi.testclient import TestClient
from evaluate import cases, final, report, ScriptedModel
from harness import RunResult, run
from server import create_app, FOLLOW_UP, demo_factory
from session_store import SessionStore

REVENUE = next(c.query for c in cases() if c.id == "revenue")
MARGIN = next(c.query for c in cases() if c.id == "margin")


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "sessions.sqlite3"

    def app(self, **kwargs):
        return create_app(mode="demo", db_path=self.path, **kwargs)

    def create(self, client):
        response = client.post("/sessions")
        self.assertEqual(response.status_code, 201)
        return response.json()["session_id"]

    def ask(self, client, ident, question, path="/query"):
        response = client.post(path, json={"query":question, "session_id":ident})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_follow_up_and_isolation(self):
        with TestClient(self.app()) as client:
            a, b = self.create(client), self.create(client)
            first = self.ask(client, a, REVENUE)
            self.assertTrue(first["persisted"])
            self.assertEqual(first["turn"], 1)
            self.ask(client, b, MARGIN)
            for ident, value, cite in [(a, 16, "BC-2025"), (b, 10, "YF-2025")]:
                second = self.ask(client, ident, FOLLOW_UP)
                self.assertTrue(second["persisted"])
                self.assertEqual(second["turn"], 2)
                self.assertEqual(second["result"]["values"], {"profit_margin":value})
                self.assertEqual(second["result"]["citations"], [cite])
                self.assertEqual([t["name"] for t in second["result"]["trace"]],
                                 ["get_report", "profit_margin"])
                turns = client.get(f"/sessions/{ident}").json()["turns"]
                self.assertEqual([t["ordinal"] for t in turns], [1, 2])
                self.assertEqual(turns[-1]["request_id"], second["request_id"])

    def test_restart_recovers_history(self):
        with TestClient(self.app()) as client:
            ident = self.create(client)
            self.ask(client, ident, REVENUE)
        with TestClient(self.app()) as restarted:
            second = self.ask(restarted, ident, FOLLOW_UP)
            self.assertEqual(second["result"]["values"], {"profit_margin":16})
            self.assertEqual(second["turn"], 2)

    def test_context_limits(self):
        store = SessionStore(self.path)
        ident = store.create()
        result = RunResult("ok", "a"*5000, {"revenue":125}, ["BC-2025"], [], 1, 1, 1, 0, 1.)
        for i in range(6):
            store.append(ident, str(i), f"question {i}", result)
        history = store.history(ident)
        self.assertLessEqual(len(history), 8)
        self.assertLessEqual(sum(len(m["content"]) for m in history), 6000)
        self.assertTrue(history)
        self.assertEqual(history[-2]["content"], "question 5")
        self.assertEqual([m["role"] for m in history], ["user","assistant"]*(len(history)//2))
        short = store.history(ident, max_turns=1)
        self.assertEqual(len(short), 2)
        self.assertEqual(len(store.read(ident)), 6)
        self.assertEqual(len(store.read(ident)[0]["answer"]), 5000)
        self.assertEqual(store.history(ident, max_chars=10), [])

    def test_stale_citations_rejected(self):
        def factory(query):
            return (demo_factory(query) if query == REVENUE else
                    ScriptedModel([final({"revenue":125}, ["BC-2025"])]))
        with TestClient(self.app(model_factory=factory)) as client:
            ident = self.create(client)
            self.ask(client, ident, REVENUE)
            second = self.ask(client, ident, "再回答一遍。")
            self.assertEqual(second["result"]["status"], "invalid_citation")
            self.assertFalse(second["persisted"])
            self.assertEqual(len(client.get(f"/sessions/{ident}").json()["turns"]), 1)

    def test_unknown_session_and_stateless_query(self):
        with TestClient(self.app()) as client:
            missing = "0"*32
            self.assertEqual(client.get(f"/sessions/{missing}").status_code, 404)
            self.assertEqual(client.post("/query",json={"query":REVENUE,"session_id":missing}).status_code,404)
            self.assertEqual(client.post("/query",json={"query":REVENUE,"session_id":"bad"}).status_code,422)
            result = client.post("/query",json={"query":REVENUE}).json()
            self.assertEqual(result["result"]["status"], "ok")
            self.assertFalse(result["persisted"])
            self.assertIsNone(result["session_id"])

    def test_same_session_conflict_other_session_allowed(self):
        entered = threading.Event()
        release = threading.Event()
        class Block:
            def complete(self, messages, tools):
                entered.set()
                if not release.wait(5):
                    raise TimeoutError()
                return final(status="insufficient_data")
        with TestClient(self.app(max_inflight=2, model_factory=lambda q:
                                 Block() if q == "blocked" else demo_factory(q))) as client:
            a, b = self.create(client), self.create(client)
            responses = []
            t = threading.Thread(target=lambda: responses.append(
                client.post("/query", json={"query":"blocked","session_id":a})))
            t.start()
            try:
                self.assertTrue(entered.wait(3))
                for path in ("/query", "/query/stream"):
                    self.assertEqual(client.post(path,json={"query":REVENUE,"session_id":a}).status_code,409)
                self.assertTrue(self.ask(client,b,REVENUE)["persisted"])
            finally:
                release.set()
                t.join(5)
            self.assertTrue(responses[0].json()["persisted"])
            self.assertEqual(self.ask(client,a,REVENUE)["turn"],2)

    def test_stream_persists_before_result(self):
        with TestClient(self.app()) as client:
            ident = self.create(client)
            with client.stream("POST","/query/stream",json={"query":REVENUE,"session_id":ident}) as response:
                payloads = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
            self.assertEqual(payloads[0]["session_id"],ident)
            self.assertTrue(payloads[-1]["persisted"])
            self.assertEqual(client.get(f"/sessions/{ident}").json()["turns"][0]["ordinal"],1)

    def test_failed_turn_not_persisted(self):
        with TestClient(self.app()) as client:
            ident = self.create(client)
            result = self.ask(client,ident,"unknown")
            self.assertEqual(result["result"]["status"],"error")
            self.assertFalse(result["persisted"])
            self.assertEqual(client.get(f"/sessions/{ident}").json()["turns"],[])

    def test_transaction_rollback(self):
        import sqlite3
        store = SessionStore(self.path)
        ident = store.create()
        r = RunResult("insufficient_data","missing",{},[],[],0,0,0,0,0.)
        store.append(ident,"unique","first",r)
        with self.assertRaises(sqlite3.IntegrityError):
            store.append(ident,"unique","duplicate",r)
        self.assertEqual(store.append(ident,"different","second",r),2)
        self.assertEqual([t["query"] for t in store.read(ident)],["first","second"])


if __name__ == "__main__":
    unittest.main()
