"""
MarketLens AI REST API routes.

Exposes clean JSON endpoints for market data, technical indicators, ML forecasting,
model comparison, explainable AI, financial sentiment, document-grounded research QA,
data pipeline freshness, and PDF report export.
"""

from __future__ import annotations

import json
import logging
import os

from flask import Blueprint, jsonify, request, send_file

from analytics.sentiment import sentiment_analyzer
from core.rate_limit import rate_limited
from core.settings import DISCLAIMER, settings
from core.validation import (
    ValidationError,
    base_symbol,
    clean_horizon,
    clean_period,
    clean_question,
    clean_sentiment_text,
    clean_symbol,
)
from ml.explainability import MODEL_LIMITATIONS
from ml.inference import inference_engine
from repositories import get_repository
from research_assistant.qa_engine import research_assistant
from services.market_data_service import StockNotFoundError, stock_service
from services.news_service import fetch_latest_news
from utils.cache import cache_key_from, get_cache, is_cache_enabled, set_cache
from workers.job_queue import job_queue

logger = logging.getLogger(__name__)

analysis_routes = Blueprint("analysis_routes", __name__)


@analysis_routes.errorhandler(ValidationError)
def _bad_request(exc):
    return jsonify({"error": str(exc)}), 400


@analysis_routes.errorhandler(StockNotFoundError)
def _not_found(exc):
    return jsonify({"error": str(exc)}), 404


@analysis_routes.errorhandler(FileNotFoundError)
def _artifact_missing(exc):
    return jsonify({"error": str(exc)}), 404


def _symbol(raw: str) -> str:
    return stock_service.repo.canonical_symbol(base_symbol(clean_symbol(raw)))


def _refresh() -> bool:
    return request.args.get("refresh", "false").lower() in ("1", "true", "yes", "on")


def _health_payload():
    data_status = stock_service.get_data_status()
    report = inference_engine.get_evaluation_report()
    return {
        "status": "ok",
        "service": "MarketLens AI",
        "environment": settings.ENV,
        "live_market_data": settings.LIVE_MARKET_DATA,
        "offline_demo_ready": data_status["offline_demo_ready"],
        "instruments_count": data_status["total_instruments"],
        "models_loaded_count": report.get("aggregate", {}).get("total_models_trained", 0),
        "ollama_enabled": settings.OLLAMA_ENABLED,
        "paid_api_required": False,
    }


# -- System & Data Status -----------------------------------------------------
@analysis_routes.route("/health", methods=["GET"])
def health():
    return jsonify(_health_payload())


@analysis_routes.route("/data-status", methods=["GET"])
def data_status():
    return jsonify(stock_service.get_data_status())


@analysis_routes.route("/stocks", methods=["GET"])
def list_stocks():
    return jsonify({"stocks": stock_service.list_supported()})


# -- Standardized v2 Query Endpoints ------------------------------------------
@analysis_routes.route("/history", methods=["GET"])
def query_history():
    sym = _symbol(request.args.get("symbol", "TCS"))
    period = clean_period(request.args.get("period", "1y"))
    return _history_response(sym, period)


@analysis_routes.route("/forecast", methods=["GET"])
def query_forecast():
    from services.prediction_service import prediction_service

    sym = _symbol(request.args.get("symbol", "TCS"))
    horizon = clean_horizon(request.args.get("horizon", 5))
    return jsonify(prediction_service.predict(sym, horizon=horizon))


@analysis_routes.route("/model-info", methods=["GET"])
def model_info():
    report = inference_engine.get_evaluation_report()
    return jsonify(
        {
            "schema_version": report.get("schema_version"),
            "generated_at": report.get("generated_at"),
            "horizons": report.get("horizons", [1, 5]),
            "aggregate": report.get("aggregate", {}),
            "supported_symbols": sorted(report.get("models", {}).keys()),
            "limitations": MODEL_LIMITATIONS,
            "disclaimer": DISCLAIMER,
        }
    )


@analysis_routes.route("/model-comparison", methods=["GET"])
def model_comparison():
    sym_raw = request.args.get("symbol")
    horizon = str(clean_horizon(request.args.get("horizon", 5)))
    report = inference_engine.get_evaluation_report()
    models = report.get("models", {})

    if sym_raw:
        sym = _symbol(sym_raw)
        entry = (models.get(sym) or {}).get(horizon)
        if not entry:
            raise StockNotFoundError(f"No evaluation metrics found for {sym} (horizon={horizon})")
        return jsonify(
            {
                "symbol": sym,
                "horizon_trading_days": int(horizon),
                "split_sizes": entry["split_sizes"],
                "selected_classifier": entry["selected_classifier"],
                "selected_regressor": entry["selected_regressor"],
                "test_summary": entry["test_summary"],
                "walk_forward_cv": entry["walk_forward_cv"],
                "test_metrics_all_models": entry["test_metrics_all_models"],
                "limitations": MODEL_LIMITATIONS,
            }
        )

    rows = []
    for s, h_map in sorted(models.items()):
        entry = h_map.get(horizon)
        if not entry:
            continue
        ts = entry["test_summary"]
        rows.append(
            {
                "symbol": s,
                "selected_classifier": entry["selected_classifier"],
                "selected_regressor": entry["selected_regressor"],
                "directional_accuracy": ts["directional_accuracy"],
                "baseline_accuracy": ts["baseline_majority_accuracy"],
                "skill_vs_baseline_pct": ts["skill_vs_baseline_pct"],
                "f1_score": ts["f1_score"],
                "roc_auc": ts["roc_auc"],
                "mae": ts["mae"],
                "naive_mae": ts["naive_mae"],
                "skill_vs_naive_mae_pct": ts["skill_vs_naive_mae_pct"],
            }
        )
    return jsonify(
        {
            "horizon_trading_days": int(horizon),
            "aggregate": report.get("aggregate", {}),
            "comparison": rows,
            "limitations": MODEL_LIMITATIONS,
        }
    )


@analysis_routes.route("/explainability", methods=["GET"])
def explainability():
    sym = _symbol(request.args.get("symbol", "TCS"))
    horizon = clean_horizon(request.args.get("horizon", 5))
    return jsonify(inference_engine.get_symbol_explainability(sym, horizon=horizon))


@analysis_routes.route("/sentiment", methods=["GET", "POST"])
@rate_limited()
def sentiment():
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        text = clean_sentiment_text(body.get("text"))
        res = sentiment_analyzer.analyze_text(text)
        return jsonify(
            {
                "text": text,
                **res,
                "benchmark_evaluation": sentiment_analyzer.evaluate_on_benchmark(),
                "limitations": sentiment_analyzer.empty_summary()["limitations"],
            }
        )
    sym = _symbol(request.args.get("symbol", "TCS"))
    return jsonify(fetch_latest_news(sym))


@analysis_routes.route("/research", methods=["POST"])
@rate_limited()
def research():
    body = request.get_json(silent=True) or {}
    question = clean_question(body.get("question"))
    raw_symbol = body.get("symbol")
    sym = _symbol(raw_symbol) if raw_symbol else None
    return jsonify(research_assistant.ask(question=question, symbol=sym))


# -- Per-Symbol Endpoints (Compatible with Existing & New UI) -----------------
def _history_response(sym: str, period: str):
    df = stock_service.get_price_history(sym, period)
    info = stock_service.get_stock(sym)
    return jsonify(
        {
            "symbol": sym,
            "name": info.get("name", sym),
            "currency": info.get("currency", "INR"),
            "period": period,
            "source": df.attrs.get("source", "bundled_sqlite"),
            "ingested_at": df.attrs.get("ingested_at"),
            "dates": df["Date"].dt.strftime("%Y-%m-%d").tolist(),
            "open": df["Open"].round(2).tolist(),
            "high": df["High"].round(2).tolist(),
            "low": df["Low"].round(2).tolist(),
            "close": df["Close"].round(2).tolist(),
            "volume": df["Volume"].fillna(0).astype(int).tolist(),
        }
    )


@analysis_routes.route("/stock/<symbol>/price", methods=["GET"])
def live_price(symbol):
    return jsonify(stock_service.get_live_price(_symbol(symbol)))


@analysis_routes.route("/stock/<symbol>/history", methods=["GET"])
def price_history(symbol):
    period = clean_period(request.args.get("period", "1y"))
    return _history_response(_symbol(symbol), period)


@analysis_routes.route("/stock/<symbol>/indicators", methods=["GET"])
def indicators(symbol):
    from services.indicator_service import get_technical_indicators

    return jsonify(get_technical_indicators(stock_service.get_price_history(_symbol(symbol), "max")))


@analysis_routes.route("/stock/<symbol>/fundamentals", methods=["GET"])
def fundamentals(symbol):
    from services.fundamentals_service import get_fundamentals

    return jsonify(get_fundamentals(_symbol(symbol)))


@analysis_routes.route("/stock/<symbol>/forecast", methods=["GET"])
def forecast(symbol):
    from services.prediction_service import prediction_service

    horizon = clean_horizon(request.args.get("horizon", 5))
    return jsonify(prediction_service.predict(_symbol(symbol), horizon))


@analysis_routes.route("/stock/<symbol>/forecast/evaluation", methods=["GET"])
def forecast_evaluation(symbol):
    from services.prediction_service import prediction_service

    return jsonify(prediction_service.evaluate_prediction(_symbol(symbol)))


@analysis_routes.route("/stock/<symbol>/risk", methods=["GET"])
def risk(symbol):
    from analytics.risk import calculate_risk as calc_risk

    sym = _symbol(symbol)
    df = stock_service.get_price_history(sym, "max")
    return jsonify(calc_risk(df))


@analysis_routes.route("/stock/<symbol>/news", methods=["GET"])
def news(symbol):
    return jsonify(fetch_latest_news(_symbol(symbol)))


@analysis_routes.route("/stock/<symbol>/analysis", methods=["GET"])
def analysis(symbol):
    from services.analysis_service import collect_analysis

    sym = _symbol(symbol)
    key = cache_key_from(f"/api/stock/{sym}/analysis", {})
    if is_cache_enabled() and not _refresh():
        cached = get_cache(key)
        if cached:
            resp = jsonify(json.loads(cached))
            resp.headers["X-Cache"] = "HIT"
            return resp
    result = collect_analysis(sym)
    payload = json.dumps(result, default=str)
    if is_cache_enabled():
        set_cache(key, payload, ttl=settings.CACHE_TTL_SECONDS)
    resp = jsonify(json.loads(payload))
    resp.headers["X-Cache"] = "BYPASS" if _refresh() else "MISS"
    return resp


@analysis_routes.route("/stock/<symbol>/agent/chat", methods=["POST"])
@rate_limited()
def agent_chat(symbol):
    body = request.get_json(silent=True) or {}
    question = clean_question(body.get("question"))
    return jsonify(research_assistant.ask(question=question, symbol=_symbol(symbol)))


@analysis_routes.route("/stock/<symbol>/report.pdf", methods=["GET"])
@rate_limited(10)
def report_pdf(symbol):
    from services.report_service import report_service

    record = report_service.generate(_symbol(symbol))
    return send_file(
        record["storage_path"],
        mimetype="application/pdf",
        as_attachment=True,
        download_name=record["file_name"],
    )


@analysis_routes.route("/jobs/<job_id>", methods=["GET"])
def job_status(job_id):
    job = job_queue.status(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@analysis_routes.route("/reports/<report_id>/download", methods=["GET"])
def download_report(report_id):
    record = get_repository().find_one("reports", id=report_id)
    if not record or not record.get("storage_path"):
        return jsonify({"error": "Report not found"}), 404
    path = os.path.abspath(record["storage_path"])
    if not path.startswith(os.path.abspath(settings.REPORTS_DIR)) or not os.path.exists(path):
        return jsonify({"error": "Report file unavailable"}), 404
    return send_file(path, mimetype="application/pdf", as_attachment=True, download_name=record["file_name"])
