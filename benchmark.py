"""Bounded loopback load test for offline demo service only (no live provider)."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from math import ceil
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse
import urllib.error
import urllib.request


def main():
    def limited(text, low, high):
        n=int(text)
        if not low<=n<=high:
            raise argparse.ArgumentTypeError(f"expected {low}..{high}")
        return n

    parser=argparse.ArgumentParser()
    parser.add_argument("--base-url",default="http://127.0.0.1:8000")
    parser.add_argument("--requests",default=80,type=lambda t:limited(t,1,2000))
    parser.add_argument("--concurrency",default=8,type=lambda t:limited(t,1,64))
    parser.add_argument("--output",default="benchmark_report.json")
    args=parser.parse_args()
    parsed=urlparse(args.base_url)
    if parsed.scheme!="http" or parsed.hostname not in ("127.0.0.1","localhost","::1") or parsed.path.rstrip("/") or parsed.username or parsed.password or parsed.query or parsed.fragment:
        parser.error("benchmark limited to loopback HTTP")
    base=args.base_url.rstrip("/")
    # No redirects to remote targets; avoid accidental billed calls.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs):
            return None
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    def get(path):
        with opener.open(base+path,timeout=5) as r:
            return json.load(r)
    health=get("/health")
    if health.get("mode")!="demo":
        parser.error("benchmark refused: service must be in demo mode")
    query=get("/demo/cases")["queries"][1]
    payload=json.dumps({"query":query},ensure_ascii=False).encode()

    def one(_):
        start=perf_counter()
        req=urllib.request.Request(base+"/query",data=payload,headers={"Content-Type":"application/json"})
        try:
            with opener.open(req,timeout=10) as r:
                body=json.load(r)
                kind="ok" if (r.status==200 and body["mode"]=="demo" and body["result"]["status"]=="ok") else "unexpected_response"
        except urllib.error.HTTPError as exc:
            kind=f"http_{exc.code}"
        except Exception as exc:
            kind=type(exc).__name__
        return kind,(perf_counter()-start)*1000

    start=perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as workers:
        results=list(workers.map(one,range(args.requests)))
    elapsed=perf_counter()-start
    counts=Counter(kind for kind,_ in results)
    good=sorted(ms for kind,ms in results if kind=="ok")
    metrics={"mode":"offline_demo","requests":args.requests,"client_concurrency":args.concurrency,
             "counts":dict(counts),"elapsed_seconds":round(elapsed,3),
             "request_attempts_per_second":round(args.requests/elapsed,2),
             "successful_requests_per_second":round(len(good)/elapsed,2),
             "successful_request_p95_ms":round(good[ceil(len(good)*.95)-1],3) if good else None,
             "server_metrics":get("/metrics")}
    Path(args.output).write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
    return 0 if good and set(counts)<= {"ok","http_429"} else 1

if __name__=="__main__":
    raise SystemExit(main())
