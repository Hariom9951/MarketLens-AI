"""API integration tests for all MarketLens AI endpoints."""

from app import app
from core.rate_limit import reset_rate_limits


def test_health_and_stocks_and_data_status():
    reset_rate_limits()
    client = app.test_client()

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json["status"] == "ok"
    assert r_health.json["paid_api_required"] is False

    r_api_health = client.get("/api/health")
    assert r_api_health.status_code == 200

    r_stocks = client.get("/api/stocks")
    assert r_stocks.status_code == 200
    symbols = {s["symbol"] for s in r_stocks.json["stocks"]}
    assert {"TCS", "NIFTY50", "SENSEX", "SP500", "AAPL"} <= symbols

    r_status = client.get("/api/data-status")
    assert r_status.status_code == 200
    assert r_status.json["offline_demo_ready"] is True
    assert r_status.json["total_instruments"] >= 20


def test_history_forecast_comparison_and_explainability():
    reset_rate_limits()
    client = app.test_client()

    r_hist = client.get("/api/history?symbol=NIFTY50&period=3mo")
    assert r_hist.status_code == 200
    assert r_hist.json["symbol"] == "NIFTY50"
    assert len(r_hist.json["dates"]) > 20

    r_fc = client.get("/api/forecast?symbol=TCS&horizon=5")
    assert r_fc.status_code == 200
    assert r_fc.json["symbol"] == "TCS"
    assert "prediction_interval_90" in r_fc.json
    assert "backtest" in r_fc.json

    r_minfo = client.get("/api/model-info")
    assert r_minfo.status_code == 200
    assert r_minfo.json["aggregate"]["total_models_trained"] >= 20

    r_comp = client.get("/api/model-comparison?symbol=TCS&horizon=5")
    assert r_comp.status_code == 200
    assert "test_metrics_all_models" in r_comp.json

    r_xai = client.get("/api/explainability?symbol=TCS&horizon=5")
    assert r_xai.status_code == 200
    assert "global_importance" in r_xai.json
    assert "local_explanation" in r_xai.json


def test_sentiment_research_pdf_and_invalid_inputs():
    reset_rate_limits()
    client = app.test_client()

    r_sent_get = client.get("/api/sentiment?symbol=TCS")
    assert r_sent_get.status_code == 200
    assert "sentiment_summary" in r_sent_get.json

    r_sent_post = client.post("/api/sentiment", json={"text": "Strong profit growth and margin expansion"})
    assert r_sent_post.status_code == 200
    assert r_sent_post.json["sentiment"] == "positive"

    r_res = client.post("/api/research", json={"question": "What is VaR?", "symbol": "TCS"})
    assert r_res.status_code == 200
    assert r_res.json["answer_mode"] == "extractive_qa"
    assert len(r_res.json["sources"]) >= 1

    r_pdf = client.get("/api/stock/INFY/report.pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.data[:4] == b"%PDF"

    # Validation error checks
    assert client.get("/api/history?symbol=../../../etc/passwd").status_code == 400
    assert client.get("/api/history?symbol=TCS&period=invalid").status_code == 400
    assert client.get("/api/forecast?symbol=TCS&horizon=99").status_code == 400
    assert client.get("/api/history?symbol=UNKNOWNTICKER").status_code == 404
    assert client.post("/api/research", json={"question": "   "}).status_code == 400
