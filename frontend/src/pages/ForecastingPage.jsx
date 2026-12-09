import React, { useEffect, useState } from "react";
import { getForecast, getStocks } from "../services/api";
import SymbolBar from "../components/ui/SymbolBar";
import { DisclaimerBanner, ErrorState, LoadingState } from "../components/ui/StateBlocks";

export default function ForecastingPage() {
  const [stocks, setStocks] = useState([]);
  const [symbol, setSymbol] = useState("TCS");
  const [horizon, setHorizon] = useState(5);
  const [forecast, setForecast] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    getStocks().then((r) => setStocks(r.stocks || [])).catch(() => {});
  }, []);

  const load = async (sym, h) => {
    setLoading(true);
    setError("");
    try {
      const data = await getForecast(sym, h);
      setForecast(data);
    } catch (err) {
      setError(err.response?.data?.error || err.message || "Could not load forecast.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load(symbol, horizon);
  }, [symbol, horizon]);

  const bt = forecast?.backtest || {};
  const interval = forecast?.prediction_interval_90 || {};
  const outlookBadge =
    forecast?.outlook === "Bullish"
      ? "badge-success"
      : forecast?.outlook === "Bearish"
      ? "badge-danger"
      : "badge-warning";

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Experimental Short-Horizon Forecasting</h1>
          <p>
            Offline-trained ML inference with calibrated directional probability, 90% residual price intervals, and
            honest chronological test accuracy.
          </p>
        </div>
        <SymbolBar
          stocks={stocks}
          symbol={symbol}
          onSymbolChange={setSymbol}
          horizon={horizon}
          onHorizonChange={setHorizon}
        />
      </div>

      {loading && <LoadingState label={`Running ${horizon}-day inference for ${symbol}...`} />}
      {!loading && error && <ErrorState message={error} onRetry={() => load(symbol, horizon)} />}

      {!loading && !error && forecast && (
        <>
          <div className="grid-4" style={{ marginBottom: 18 }}>
            <div className="card">
              <div className="kpi-label">Experimental Outlook</div>
              <div className="kpi-value">
                <span className={`badge ${outlookBadge}`} style={{ fontSize: "1rem", padding: "5px 14px" }}>
                  {forecast.outlook}
                </span>
              </div>
              <div className="kpi-sub">
                P(Up): {(forecast.probability_up * 100).toFixed(1)}% · Confidence: {(forecast.confidence * 100).toFixed(1)}%
              </div>
            </div>

            <div className="card">
              <div className="kpi-label">Point Price Forecast ({forecast.target_date})</div>
              <div className="kpi-value">{forecast.predicted_price?.toLocaleString()}</div>
              <div className={`kpi-sub ${forecast.expected_return_pct >= 0 ? "up" : "down"}`}>
                Base: {forecast.base_price?.toLocaleString()} ({forecast.expected_return_pct >= 0 ? "+" : ""}
                {forecast.expected_return_pct}%)
              </div>
            </div>

            <div className="card">
              <div className="kpi-label">90% Residual Prediction Band</div>
              <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
                {interval.lower_price?.toLocaleString()} – {interval.upper_price?.toLocaleString()}
              </div>
              <div className="kpi-sub">
                Val std: ±{interval.residual_std_pct}%
                {interval.empirical_test_coverage_pct != null
                  ? ` · Empirical test coverage: ${interval.empirical_test_coverage_pct}%`
                  : ""}
              </div>
            </div>

            <div className="card">
              <div className="kpi-label">Held-Out Test Accuracy</div>
              <div className="kpi-value">{(bt.directional_accuracy * 100).toFixed(1)}%</div>
              <div className="kpi-sub">
                Majority Baseline: {(bt.baseline_accuracy * 100).toFixed(1)}% (Skill: {bt.skill_vs_baseline_pct >= 0 ? "+" : ""}
                {bt.skill_vs_baseline_pct} pp)
              </div>
            </div>
          </div>

          <div className="grid-2" style={{ marginBottom: 18 }}>
            <div className="card">
              <h3 className="card-title">
                <span>Selected Models & Artifact Metadata</span>
                <span className="badge mono">{forecast.model_version}</span>
              </h3>
              <table className="data-table">
                <tbody>
                  <tr>
                    <td>Classifier</td>
                    <td className="mono">{forecast.selected_classifier}</td>
                  </tr>
                  <tr>
                    <td>Regressor</td>
                    <td className="mono">{forecast.selected_regressor}</td>
                  </tr>
                  <tr>
                    <td>Prediction Date → Target Date</td>
                    <td className="mono">{forecast.prediction_date} → {forecast.target_date}</td>
                  </tr>
                  <tr>
                    <td>Test F1 / ROC-AUC</td>
                    <td className="mono">{bt.f1_score} / {bt.roc_auc}</td>
                  </tr>
                  <tr>
                    <td>Test Price MAE vs Naive Random Walk</td>
                    <td className="mono">{bt.mae} vs {bt.naive_mae} ({bt.skill_vs_naive_mae_pct >= 0 ? "+" : ""}{bt.skill_vs_naive_mae_pct}% skill)</td>
                  </tr>
                  <tr>
                    <td>Validation Protocol</td>
                    <td>{bt.method}</td>
                  </tr>
                </tbody>
              </table>
            </div>

            <div className="card">
              <h3 className="card-title">Top Local Drivers for This Forecast</h3>
              {(forecast.local_explanation?.top_drivers || []).map((d) => (
                <div key={d.feature} style={{ display: "flex", justifyContent: "space-between", padding: "7px 0", borderBottom: "1px solid var(--border)" }}>
                  <div>
                    <strong>{d.label}</strong>
                    <div className="muted mono" style={{ fontSize: "0.78rem" }}>
                      {d.feature} = {d.feature_value}
                    </div>
                  </div>
                  <span className={`badge ${d.impact === "bullish" ? "badge-success" : d.impact === "bearish" ? "badge-danger" : ""}`}>
                    {d.direction_contribution >= 0 ? "+" : ""}{d.direction_contribution.toFixed(4)}
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="card">
            <h3 className="card-title">What This Model Cannot Reliably Predict</h3>
            <ul style={{ margin: 0, paddingLeft: 20, color: "var(--text-2)", fontSize: "0.9rem" }}>
              {(forecast.limitations || []).map((item, idx) => (
                <li key={idx} style={{ marginBottom: 6 }}>{item}</li>
              ))}
            </ul>
          </div>

          <DisclaimerBanner />
        </>
      )}
    </div>
  );
}
