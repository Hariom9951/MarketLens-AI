"""
Export a compact precomputed `frontend/public/static_demo.json` payload for the
optional GitHub Pages static fallback demo (clearly labeled as static data).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.repository import MarketDataRepository  # noqa: E402
from ml.inference import inference_engine  # noqa: E402


def main() -> None:
    repo = MarketDataRepository()
    report = inference_engine.get_evaluation_report()
    models = report.get("models", {})

    comparison = {}
    for h in ("1", "5"):
        rows = []
        for sym, h_map in sorted(models.items()):
            entry = h_map.get(h)
            if not entry:
                continue
            ts = entry["test_summary"]
            rows.append(
                {
                    "symbol": sym,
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
        comparison[h] = {
            "horizon_trading_days": int(h),
            "aggregate": report.get("aggregate", {}),
            "comparison": rows,
        }

    forecasts = {}
    explainability = {}
    for sym in ("TCS", "INFY", "RELIANCE", "NIFTY50", "SENSEX", "SP500", "AAPL"):
        forecasts[sym] = {}
        explainability[sym] = {}
        for h in (1, 5):
            try:
                forecasts[sym][str(h)] = inference_engine.predict(sym, horizon=h)
                explainability[sym][str(h)] = inference_engine.get_symbol_explainability(sym, horizon=h)
            except Exception:
                pass

    out = {
        "static_notice": "Precomputed static snapshot data — not running live Python inference.",
        "stocks": repo.list_instruments(),
        "data_status": {
            "total_instruments": len(repo.get_all_freshness()),
            "live_market_data_enabled": False,
            "offline_demo_ready": True,
            "datasets": repo.get_all_freshness(),
        },
        "model_info": {
            "schema_version": report.get("schema_version"),
            "generated_at": report.get("generated_at"),
            "horizons": report.get("horizons", [1, 5]),
            "aggregate": report.get("aggregate", {}),
        },
        "model_comparison": comparison,
        "forecasts": forecasts,
        "explainability": explainability,
    }

    dest = PROJECT_ROOT / "frontend" / "public" / "static_demo.json"
    dest.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {dest} ({dest.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
