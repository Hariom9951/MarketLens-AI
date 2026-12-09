"""Tests for financial sentiment analyzer and document-grounded extractive research assistant."""

from analytics.sentiment import FinancialSentimentAnalyzer
from research_assistant.optional_llm import ollama_available
from research_assistant.qa_engine import ResearchAssistant


def test_sentiment_word_boundaries_prevent_substring_false_positives():
    analyzer = FinancialSentimentAnalyzer()
    neutral_res = analyzer.analyze_text("Routine system update scheduled for maintenance window.")
    assert neutral_res["sentiment"] == "neutral"
    assert neutral_res["matched_terms"] == []


def test_sentiment_handles_negation_and_benchmark():
    analyzer = FinancialSentimentAnalyzer()
    pos = analyzer.analyze_text("Quarterly profit beats estimates with strong revenue growth.")
    neg = analyzer.analyze_text("Company faces sharp earnings miss and regulatory penalty.")
    negated = analyzer.analyze_text("Revenue showed no growth during the quarter.")
    assert pos["sentiment"] == "positive"
    assert neg["sentiment"] == "negative"
    assert negated["score"] < 0
    bench = analyzer.evaluate_on_benchmark()
    assert bench["benchmark_size"] >= 10
    assert bench["accuracy"] >= 0.75


def test_research_assistant_diverse_queries_and_citations():
    assistant = ResearchAssistant()
    assert ollama_available() is False

    queries = [
        ("How is RSI-14 interpreted and what are its limitations?", "TCS", "Technical Indicators"),
        ("Why does MarketLens AI prevent random train-test shuffling?", "", "Machine Learning Evaluation"),
        ("What does Value at Risk VaR measure?", "", "Financial Market Terminology"),
        ("What are the key business drivers and risks for Tata Consultancy Services?", "TCS", "Tata Consultancy Services"),
        ("Explain NIFTY 50, SENSEX, and S&P 500 benchmarks.", "NIFTY50", "Indices"),
    ]
    for q, sym, expected_title_part in queries:
        res = assistant.ask(q, symbol=sym or None)
        assert res["answer_mode"] == "extractive_qa"
        assert res["insufficient_evidence"] is False
        doc_sources = [s for s in res["sources"] if s["kind"] == "retrieved_document"]
        assert len(doc_sources) >= 1
        assert any(expected_title_part.lower() in s["title"].lower() for s in doc_sources)
        assert all(s.get("excerpt") for s in doc_sources)
    assert res["retrieval_benchmark"]["hit_at_3"] >= 0.75


def test_research_assistant_insufficient_evidence_guard():
    assistant = ResearchAssistant()
    res = assistant.ask("xyzzyx nonexistent unicorn quantum recipe")
    assert res["answer_mode"] == "extractive_qa"
    assert res["insufficient_evidence"] is True
    assert "Insufficient evidence" in res["answer"]
