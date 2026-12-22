"""Exercise the real HTTP transport against a local fake compatible endpoint."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from evaluate import report, final
from harness import DeepSeekModel, run

class TransportTest(unittest.TestCase):
    def test_tool_call_round_trip(self):
        requests=[]
        responses=iter([report(),final({"revenue":125},["BC-2025"])])
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append({"path":self.path,"auth":self.headers.get("Authorization"),"payload":payload})
                body=json.dumps({"choices":[{"message":next(responses)}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def log_message(self,*args):
                pass
        with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                port=server.server_address[1]
                model=DeepSeekModel("fake-test-key",f"http://127.0.0.1:{port}/chat/completions","fake-model")
                r=run(model,"测试")
                self.assertEqual(r.status,"ok")
                self.assertEqual(r.values,{"revenue":125})
                self.assertEqual(len(requests),2)
                self.assertEqual(requests[0]["auth"],"Bearer fake-test-key")
                self.assertEqual(requests[0]["path"],"/chat/completions")
                self.assertIn("tools",requests[0]["payload"])
                self.assertEqual(requests[1]["payload"]["messages"][-1]["role"],"tool")
                self.assertEqual(requests[1]["payload"]["messages"][-1]["tool_call_id"],"call_1")
            finally:
                server.shutdown()
                thread.join(3)

if __name__=="__main__":
    unittest.main()
