"""
Hybrid SQLite FTS5 + TF-IDF cosine passage retriever and ranker.

Runs completely offline with zero external vector databases or paid APIs.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from research_assistant.corpus import DEFAULT_DOCS_DIR, load_corpus_chunks

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


class HybridRetriever:
    def __init__(self, docs_dir: Path = DEFAULT_DOCS_DIR):
        self.docs_dir = Path(docs_dir)
        self.chunks: List[Dict] = load_corpus_chunks(self.docs_dir)
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._fts_conn: Optional[sqlite3.Connection] = None
        self._build_indices()

    def _build_indices(self) -> None:
        if not self.chunks:
            return
        corpus_texts = [f"{c['title']}. {c['text']}" for c in self.chunks]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus_texts)

        # In-memory SQLite FTS5 index for fast lexical BM25 matching
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.execute(
            "CREATE VIRTUAL TABLE docs_fts USING fts5(chunk_id UNINDEXED, scope UNINDEXED, title, text)"
        )
        conn.executemany(
            "INSERT INTO docs_fts (chunk_id, scope, title, text) VALUES (?, ?, ?, ?)",
            [(c["chunk_id"], c["scope"], c["title"], c["text"]) for c in self.chunks],
        )
        conn.commit()
        self._fts_conn = conn

    def _fts_scores(self, query: str, allowed_scopes: List[str]) -> Dict[str, float]:
        if self._fts_conn is None:
            return {}
        tokens = [t for t in TOKEN_RE.findall(query.lower()) if len(t) >= 2]
        if not tokens:
            return {}
        fts_query = " OR ".join(dict.fromkeys(tokens[:12]))
        try:
            rows = self._fts_conn.execute(
                "SELECT chunk_id, scope, bm25(docs_fts) AS rank FROM docs_fts WHERE docs_fts MATCH ? LIMIT 30",
                (fts_query,),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        scores = {}
        for cid, scope, rank in rows:
            if scope in allowed_scopes:
                # SQLite FTS5 bm25() returns more negative values for stronger matches.
                mag = max(0.0, -float(rank))
                scores[cid] = mag / (1.0 + mag)
        return scores

    def retrieve(
        self,
        query: str,
        symbol: Optional[str] = None,
        top_k: int = 4,
        min_score: float = 0.06,
    ) -> List[Dict]:
        if not self.chunks or self._vectorizer is None or not query.strip():
            return []

        canon = (symbol or "").upper().split(".")[0]
        allowed_scopes = ["MARKET"] + ([canon] if canon else [])

        q_vec = self._vectorizer.transform([query])
        cos_sims = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
        fts_map = self._fts_scores(query, allowed_scopes)

        ranked = []
        for idx, chunk in enumerate(self.chunks):
            if chunk["scope"] not in allowed_scopes:
                continue
            tfidf_score = float(cos_sims[idx])
            fts_score = float(fts_map.get(chunk["chunk_id"], 0.0))
            scope_boost = 1.05 if canon and chunk["scope"] == canon else 1.0
            combined = (0.75 * tfidf_score + 0.25 * fts_score) * scope_boost
            if combined < min_score:
                continue
            ranked.append(
                {
                    **chunk,
                    "tfidf_score": round(tfidf_score, 4),
                    "fts_score": round(fts_score, 4),
                    "score": round(combined, 4),
                }
            )

        ranked.sort(key=lambda r: r["score"], reverse=True)
        seen_docs = set()
        unique = []
        for item in ranked:
            doc_key = item["chunk_id"].split(":")[0]
            if doc_key in seen_docs:
                continue
            seen_docs.add(doc_key)
            unique.append(item)
            if len(unique) >= top_k:
                break
        return unique

    def evaluate_retrieval(self) -> Dict:
        """Measure Hit@3 and MRR on deterministic educational benchmark queries."""
        benchmark = [
            ("How is RSI-14 calculated and what is overbought?", "Technical Indicators Guide"),
            ("Why is random shuffling wrong for stock time series?", "Machine Learning Evaluation"),
            ("What does Value at Risk VaR measure?", "Financial Market Terminology"),
            ("What are the key risks for Tata Consultancy Services?", "Tata Consultancy Services"),
        ]
        hits, rr = 0, []
        for query, expected_title_substr in benchmark:
            res = self.retrieve(query, symbol="TCS", top_k=3, min_score=0.01)
            rank_found = None
            for i, item in enumerate(res, start=1):
                if expected_title_substr.lower() in item["title"].lower():
                    rank_found = i
                    break
            if rank_found is not None:
                hits += 1
                rr.append(1.0 / rank_found)
            else:
                rr.append(0.0)
        return {
            "queries": len(benchmark),
            "hit_at_3": round(hits / len(benchmark), 4),
            "mrr": round(float(np.mean(rr)), 4),
            "indexed_chunks": len(self.chunks),
        }
