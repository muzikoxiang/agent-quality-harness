"""Small retrieval index with strict metadata filters.

Default: normalized character-ngram TF-IDF (lexical, not neural embeddings).
Optional: local SentenceTransformer + FAISS IndexFlatIP (no model download).
Each record in this demo is synthetic, not a real financial disclosure.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import log, sqrt
import re
from typing import Iterable


@dataclass(frozen=True)
class Document:
    id: str
    company: str
    year: int
    revenue: str
    profit: str
    text: str


def documents_from_reports(reports):
    return [
        Document(record["id"], company, year, record["revenue"], record["profit"],
                 f"{company} {year}年 年度财务报告 财报 营业收入 营收 收入 净利润 盈利 "
                 f"营业收入{record['revenue']}百万元 净利润{record['profit']}百万元")
        for (company, year), record in reports.items()
    ]


def terms(text: str) -> list[str]:
    tokens = []
    for chunk in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", text.lower()):
        if re.match(r"[\u3400-\u9fff]", chunk):
            tokens.extend(chunk)
            tokens.extend(chunk[i:i+2] for i in range(len(chunk) - 1))
        else:
            tokens.append(chunk)
    return tokens


class LexicalIndex:
    """Reference exact cosine retrieval using sparse normalized vectors."""
    name = "char_ngram_tfidf"
    def __init__(self, documents: Iterable[Document]):
        self.docs = tuple(documents)
        counts = [Counter(terms(doc.text)) for doc in self.docs]
        df = Counter(token for row in counts for token in row)
        self.idf = {token: log((len(counts)+1)/(n+1))+1 for token, n in df.items()}
        self.vectors = tuple(self._vector(row) for row in counts)

    def _vector(self, counts):
        weighted = {token: (1+log(n))*self.idf[token]
                    for token, n in counts.items() if token in self.idf}
        norm = sqrt(sum(value*value for value in weighted.values()))
        return {token: value/norm for token, value in weighted.items()} if norm else {}

    def search(self, query, company="", year=0, top_k=3):
        if not 1 <= top_k <= 10:
            raise ValueError("invalid top_k")
        if not query.strip():
            return []
        q = self._vector(Counter(terms(query)))
        if not q:
            return []
        scored = []
        for doc, vec in zip(self.docs, self.vectors):
            if company and doc.company != company or year and doc.year != year:
                continue
            score = sum(v*vec.get(token, 0.0) for token, v in q.items())
            if score > 0:
                scored.append((doc, score))
        scored.sort(key=lambda item: (-item[1], item[0].id))
        return scored[:top_k]


class FaissIndex:
    """Optional local dense backend; dependency/model files are user-provided.

    Embeddings and index initialized once. Metadata candidates use exact inner
    product against a restricted subset; all-corpus search uses IndexFlatIP.
    This is exact retrieval, not ANN.
    """
    name = "faiss_dense_flatip"
    def __init__(self, documents: Iterable[Document], model_path: str):
        from pathlib import Path
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer
        if not Path(model_path).is_dir():
            raise ValueError("FAISS_MODEL_PATH must be a local model directory")
        self.docs = tuple(documents)
        self.faiss, self.np = faiss, np
        self.model = SentenceTransformer(model_path, local_files_only=True, trust_remote_code=False)
        # SentenceTransformer inference may have shared state. Serialize encode.
        import threading
        self.lock = threading.Lock()
        self.vectors = np.ascontiguousarray(self.model.encode(
            [d.text for d in self.docs], normalize_embeddings=True,
            convert_to_numpy=True), dtype=np.float32)
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)

    def search(self, query, company="", year=0, top_k=3):
        if not 1 <= top_k <= 10:
            raise ValueError("invalid top_k")
        if not query.strip():
            return []
        ids = [i for i, doc in enumerate(self.docs)
               if (not company or doc.company == company) and (not year or doc.year == year)]
        if not ids:
            return []
        with self.lock:
            q = self.np.ascontiguousarray(self.model.encode(
                [query], normalize_embeddings=True, convert_to_numpy=True),
                dtype=self.np.float32)
        if len(ids) == len(self.docs):
            scores, positions = self.index.search(q, min(top_k, len(ids)))
            ranked = [(self.docs[int(pos)], float(score))
                      for pos, score in zip(positions[0], scores[0]) if pos >= 0]
        else:
            scores = self.vectors[ids] @ q[0]
            ranked = [(self.docs[i], float(score)) for i, score in zip(ids, scores)]
        ranked = [(doc, score) for doc, score in ranked if score > 0]
        ranked.sort(key=lambda item: (-item[1], item[0].id))
        return ranked[:top_k]
