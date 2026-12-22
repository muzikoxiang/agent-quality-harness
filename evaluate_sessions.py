"""Small HTTP conversation regression; live API usage requires --live."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

FIRST = "北辰科技2025年营收是多少（百万元）？"
OTHER = "计算远帆科技2025年的净利率（百分数）。"
FOLLOW = "那它2025年的净利率是多少？"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--live", action="store_true")
    p.add_argument("--output", default="eval_sessions.json")
    a = p.parse_args()
    address = urlsplit(a.url)
    if address.scheme != "http" or address.hostname not in ("127.0.0.1", "localhost", "::1") or address.username or address.password:
        p.error("Only local HTTP servers are supported")
    base = a.url.rstrip("/")
    def request(path, payload=None):
        body = None if payload is None else json.dumps(payload).encode()
        with urlopen(Request(base+path, data=body, headers={"Content-Type":"application/json"}),timeout=90) as r:
            return json.load(r)
    health = request("/health")
    expected_mode = "live" if a.live else "demo"
    if health["mode"] != expected_mode:
        p.error(f"Expected {expected_mode} server; got {health['mode']}")
    a_id, b_id = (request("/sessions",{})["session_id"] for _ in range(2))
    results = []
    def ask(label, ident, query, expected, cite, turn):
        actual = request("/query",{"session_id":ident,"query":query})
        r = actual["result"]
        tools = [t["name"] for t in r["trace"] if t.get("event")=="tool" and t.get("outcome")=="ok"]
        checks = {
            "status":r["status"]=="ok", "value":r["values"]==expected,
            "citations":r["citations"]==[cite], "persisted":actual["persisted"] is True,
            "sequence":actual["turn"]==turn, "session":actual["session_id"]==ident,
            "fresh_lookup":any(t in tools for t in ("get_report","search_reports")),
            "calculation":"profit_margin" not in expected or "profit_margin" in tools,
        }
        passed = all(checks.values())
        print("PASS" if passed else "FAIL", label, r["values"])
        results.append({"id":label,"pass":passed,"checks":checks,"actual":actual})
    ask("first_company",a_id,FIRST,{"revenue":125},"BC-2025",1)
    ask("other_company",b_id,OTHER,{"profit_margin":10},"YF-2025",1)
    ask("follow_up_a",a_id,FOLLOW,{"profit_margin":16},"BC-2025",2)
    ask("follow_up_b",b_id,FOLLOW,{"profit_margin":10},"YF-2025",2)
    for ident,label,expected in [(a_id,"history_a",FIRST),(b_id,"history_b",OTHER)]:
        actual = request(f"/sessions/{ident}")["turns"]
        passed = [t["ordinal"] for t in actual]==[1,2] and [t["query"] for t in actual]==[expected,FOLLOW]
        print("PASS" if passed else "FAIL",label)
        results.append({"id":label,"pass":passed,"actual":actual})
    count = sum(r["pass"] for r in results)
    Path(a.output).write_text(json.dumps({"mode":expected_mode,"retrieval_backend": health["retrieval_backend"],
        "passed":count,"total":len(results),"results":results},ensure_ascii=False,indent=2))
    print(f"{count}/{len(results)} passed")
    return 0 if count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
