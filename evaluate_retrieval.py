"""Tiny labeled regression dataset; not a production RAG benchmark."""
import argparse
import json
from pathlib import Path
from harness import REPORTS
from retrieval import documents_from_reports, LexicalIndex, FaissIndex

CASES = [
    {"id":"bc_latest","query":"北辰科技2025年营收","company":"","year":0,"relevant":["BC-2025"]},
    {"id":"bc_previous","query":"北辰科技2024年财报","company":"","year":0,"relevant":["BC-2024"]},
    {"id":"yf_income","query":"远帆科技2025年净利润","company":"","year":0,"relevant":["YF-2025"]},
    {"id":"lj_zero","query":"零基科技2024年营业收入","company":"","year":0,"relevant":["LJ-2024"]},
    {"id":"two_periods","query":"北辰科技2024及2025年营收比较","company":"北辰科技","year":0,"relevant":["BC-2024","BC-2025"]},
    {"id":"filter_year","query":"北辰科技2024年利润","company":"北辰科技","year":2025,"relevant":["BC-2025"]},
    {"id":"missing_year","query":"北辰科技2030年营业收入","company":"北辰科技","year":2030,"relevant":[]},
    {"id":"missing_company","query":"不存在公司年度报告","company":"不存在公司","year":2025,"relevant":[]},
]

def evaluate(index):
    rows = []
    for c in CASES:
        relevant = set(c["relevant"])
        results = index.search(c["query"], c["company"], c["year"], top_k=3)
        ids = [doc.id for doc, _ in results]
        recall1 = len(set(ids[:1]) & relevant)/len(relevant) if relevant else None
        recall3 = len(set(ids[:3]) & relevant)/len(relevant) if relevant else None
        rr = next((1/(i+1) for i,d in enumerate(ids) if d in relevant),0.0) if relevant else None
        passed = (recall3==1 and (len(relevant)>1 or recall1==1)) if relevant else not ids
        rows.append({**c,"returned":ids,"recall@1":recall1,"recall@3":recall3,"rr":rr,"pass":passed})
    positives = [r for r in rows if r["relevant"]]
    return {"backend":index.name,"passed":sum(r["pass"] for r in rows),"total":len(rows),
            "positive_queries":len(positives),
            "recall@1":sum(r["recall@1"] for r in positives)/len(positives),
            "recall@3":sum(r["recall@3"] for r in positives)/len(positives),
            "mrr@3":sum(r["rr"] for r in positives)/len(positives),
            "results":rows}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model-path",help="Optional local SentenceTransformer model directory; use FAISS")
    parser.add_argument("--output",default="retrieval_report.json")
    args=parser.parse_args()
    docs=documents_from_reports(REPORTS)
    index=FaissIndex(docs,args.model_path) if args.model_path else LexicalIndex(docs)
    report=evaluate(index)
    Path(args.output).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    for row in report["results"]:
        print("PASS" if row["pass"] else "FAIL",row["id"],row["returned"])
    print(f"{report['passed']}/{report['total']} passed; Recall@1={report['recall@1']:.3f}; Recall@3={report['recall@3']:.3f}; MRR@3={report['mrr@3']:.3f}")
    return int(report["passed"]!=report["total"])

if __name__=="__main__":
    raise SystemExit(main())
