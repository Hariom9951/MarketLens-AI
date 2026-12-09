"""
Extractive document-grounded financial research assistant.

Combines:
1. Hybrid SQLite FTS5 + TF-IDF passage retrieval over curated financial & company docs.
2. Sentence-level extractive QA over retrieved passages with exact `[id]` citations.
3. Optional quantitative grounding (OHLCV, indicators, ML forecast, risk) when a symbol is selected.
4. Explicit insufficient-evidence handling when no retrieved passage exceeds relevance threshold.
5. Transparent labeling (`answer_mode: "extractive_qa"`, never misrepresented as LLM-generated).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Dict, List, Optional

from analytics.indicators import get_technical_indicators
from analytics.risk import calculate_risk
from data.repository import MarketDataRepository
from ml.inference import inference_engine
from research_assistant.optional_llm import try_ollama_synthesize
from research_assistant.retriever import HybridRetriever

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[a-zA-Z0-9]{2,}")

EDUCATIONAL_DISCLAIMER = (
    "MarketLens AI is an educational research platform. Extractive answers synthesize curated "
    "documents and historical statistics; they are not personalized investment advice."
)


class ResearchAssistant:
    def __init__(self, retriever: Optional[HybridRetriever] = None, repo: Optional[MarketDataRepository] = None):
        self.retriever = retriever or HybridRetriever()
        self.repo = repo or MarketDataRepository()

    @staticmethod
    def _best_sentences(passage: str, query_tokens: set, max_sentences: int = 2) -> str:
        sentences = [s.strip() for s in SENTENCE_RE.split(passage.strip()) if len(s.strip()) > 20]
        if not sentences:
            return passage[:300]
        scored = []
        for idx, sent in enumerate(sentences):
            sent_tokens = set(WORD_RE.findall(sent.lower()))
            overlap = len(sent_tokens & query_tokens)
            scored.append((overlap, -idx, sent))
        scored.sort(reverse=True)
        chosen = [s for _, _, s in scored[:max_sentences]]
        return " ".join(chosen)

    def _quantitative_context(self, symbol: str, question: str) -> tuple[List[str], Dict, List[Dict]]:
        q_lower = question.lower()
        df = self.repo.get_prices(symbol)
        if df is None or df.empty:
            return [], {}, []

        facts, structured, extra_sources = [], {}, []
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest
        chg_pct = ((float(latest["Close"]) / float(prev["Close"])) - 1.0) * 100.0
        as_of = latest["Date"].strftime("%Y-%m-%d")

        need_price = any(k in q_lower for k in ("price", "close", "performance", "history", "return", "market"))
        need_ind = any(k in q_lower for k in ("rsi", "macd", "bollinger", "sma", "ema", "indicator", "technical", "trend"))
        need_ml = any(k in q_lower for k in ("forecast", "predict", "outlook", "model", "accuracy", "auc", "f1", "up", "down"))
        need_risk = any(k in q_lower for k in ("risk", "volatility", "var", "drawdown", "sharpe"))

        if need_price or not (need_ind or need_ml or need_risk):
            facts.append(
                f"Market Data ({symbol} as of {as_of}): Close {latest['Close']:.2f} ({chg_pct:+.2f}% d/d), "
                f"source `{df.attrs.get('source', 'bundled_sqlite')}`."
            )
            extra_sources.append(
                {
                    "id": f"M-{symbol}",
                    "kind": "market_data",
                    "title": f"{symbol} Historical OHLCV",
                    "source": df.attrs.get("source", "bundled_sqlite"),
                    "published_at": as_of,
                }
            )

        ind = None
        if need_ind or need_risk:
            ind = get_technical_indicators(df, series_points=30)
            latest_ind = ind["latest"]
            structured["technical_bias"] = ind["technical_bias"]
            if need_ind:
                facts.append(
                    f"Technical Indicators ({ind['technical_bias']}): RSI(14)={latest_ind['rsi_14']}, "
                    f"MACD={latest_ind['macd']} vs signal {latest_ind['macd_signal']}, "
                    f"SMA(50)={latest_ind['sma_50']}."
                )

        pred = None
        if need_ml:
            try:
                pred = inference_engine.predict(symbol, horizon=5, df=df)
                bt = pred["backtest"]
                structured["forecast"] = {
                    "outlook": pred["outlook"],
                    "probability_up": pred["probability_up"],
                    "directional_accuracy": bt["directional_accuracy"],
                    "baseline_accuracy": bt["baseline_accuracy"],
                }
                facts.append(
                    f"Experimental 5-Day ML Model ({pred['selected_classifier']}): {pred['outlook']} "
                    f"(P(up)={pred['probability_up']*100:.1f}%, expected price {pred['predicted_price']}). "
                    f"Out-of-sample test accuracy: {bt['directional_accuracy']*100:.1f}% vs baseline {bt['baseline_accuracy']*100:.1f}%."
                )
                extra_sources.append(
                    {
                        "id": f"ML-{symbol}",
                        "kind": "model_output",
                        "title": f"Model {pred['model_version']}",
                        "source": "MarketLens Offline-Trained Artifact",
                        "published_at": pred["prediction_date"],
                    }
                )
            except FileNotFoundError:
                facts.append(f"No pre-trained ML artifact is currently loaded for {symbol}.")

        if need_risk:
            risk = calculate_risk(df, prediction=pred, indicators=ind)
            structured["risk_level"] = risk["risk_level"]
            facts.append(
                f"Risk Profile ({risk['risk_level']}): 1Y Volatility={risk['annualized_volatility']*100:.1f}%, "
                f"Max Drawdown={risk['max_drawdown_1y']*100:.1f}%, 1-day 95% VaR={risk['var_95_1d']*100:.2f}%."
            )

        return facts, structured, extra_sources

    def ask(self, question: str, symbol: Optional[str] = None, top_k: int = 4) -> Dict:
        canon = self.repo.canonical_symbol(symbol) if symbol else None
        passages = self.retriever.retrieve(question, symbol=canon, top_k=top_k)
        query_tokens = set(WORD_RE.findall(question.lower()))

        quant_facts, structured, quant_sources = (
            self._quantitative_context(canon, question) if canon else ([], {}, [])
        )

        citations = []
        extracted_lines = []
        for idx, p in enumerate(passages, start=1):
            snippet = self._best_sentences(p["text"], query_tokens, max_sentences=2)
            extracted_lines.append(f"[{idx}] **{p['title']}**: {snippet}")
            citations.append(
                {
                    "id": idx,
                    "kind": "retrieved_document",
                    "title": p["title"],
                    "source": p["source"],
                    "doc_type": p["doc_type"],
                    "scope": p["scope"],
                    "relevance_score": p["score"],
                    "excerpt": p["text"][:360],
                }
            )

        insufficient = (len(citations) == 0) and (len(quant_facts) == 0)

        if insufficient:
            answer_text = (
                "Insufficient evidence in the indexed corpus to answer this question reliably. "
                "Try asking about technical indicators (RSI, MACD, Bollinger Bands), risk metrics (VaR, drawdown), "
                "ML evaluation & data leakage, or supported NSE/BSE/International instruments."
            )
            mode = "extractive_qa"
        else:
            sections = []
            if quant_facts:
                sections.append("**Quantitative Evidence**\n" + "\n".join(f"- {f}" for f in quant_facts))
            if extracted_lines:
                sections.append("**Retrieved Knowledge Evidence (Extractive QA)**\n" + "\n".join(extracted_lines))

            llm_text = try_ollama_synthesize(
                question, "\n".join(quant_facts), "\n".join(extracted_lines)
            )
            if llm_text:
                answer_text = llm_text
                mode = "ollama_local"
            else:
                answer_text = "\n\n".join(sections)
                mode = "extractive_qa"

        return {
            "question": question,
            "symbol": canon,
            "answer": answer_text,
            "answer_mode": mode,
            "answer_mode_label": (
                "Extractive Document QA (No Paid LLM)" if mode == "extractive_qa" else "Local Ollama LLM"
            ),
            "insufficient_evidence": insufficient,
            "structured_context": structured,
            "sources": citations + quant_sources,
            "retrieval_benchmark": self.retriever.evaluate_retrieval(),
            "disclaimer": EDUCATIONAL_DISCLAIMER,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }


research_assistant = ResearchAssistant()
