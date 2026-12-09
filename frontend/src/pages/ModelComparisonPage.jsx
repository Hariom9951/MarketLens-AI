import React, { useEffect, useState } from "react";
import { getModelComparison, getStocks } from "../services/api";
import { DisclaimerBanner, ErrorState, LoadingState } from "../components/ui/StateBlocks";

export default function ModelComparisonPage() {
  const [stocks, setStocks] = useState([]);
  const [symbol, setSymbol] = useState("TCS");
  const [horizon, setHorizon] = useState(5);
  const [leaderboard, setLeaderboard] = useState(null);
  const [detail, setDetail] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    getStocks().then((r) => setStocks(r.stocks || [])).catch(() => {});
  }, []);

  const load = async (sym, h) => {
    setLoading(true);
    setError("");
    try {
      const [lb, det] = await Promise.all([
        getModelComparison("", h),
        getModelComparison(sym, h),
      ]);
      setLeaderboard(lb);
      setDetail(det);
    } catch (err) {
      setError(err.response?.data?.error || err.message || "Could not load model comparison.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load(symbol, horizon);
  }, [symbol, horizon]);

  if (loading) return <LoadingState label="Loading chronological model comparison metrics..." />;
  if (error) return <ErrorState message={error} onRetry={() => load(symbol, horizon)} />;

  const clsAll = detail?.test_metrics_all_models?.classifiers || {};
  const regAll = detail?.test_metrics_all_models?.regressors || {};
  const cm = detail?.test_summary?.confusion_matrix || [[0, 0], [0, 0]];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Model Comparison & Out-of-Sample Benchmarking</h1>
          <p>
            Honest chronological test evaluation across all candidate models and naive baselines (including
            underperforming models).
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <select className="select" value={symbol} onChange={(e) => setSymbol(e.target.value)} aria-label="Select symbol">
            {stocks.map((s) => (
              <option key={s.symbol} value={s.symbol}>{s.symbol} — {s.name}</option>
            ))}
          </select>
          {[1, 5].map((h) => (
            <button
              key={h}
              type="button"
              className={`btn ${horizon === h ? "btn-primary" : ""}`}
              onClick={() => setHorizon(h)}
            >
              {h}-Day Horizon
            </button>
          ))}
        </div>
      </div>

      {detail && (
        <div className="grid-2" style={{ marginBottom: 20 }}>
          <div className="card">
            <div className="card-title">
              <span>{symbol} — Candidate Classifiers (Held-Out Test Set)</span>
              <span className="badge">{detail.split_sizes.test} test days</span>
            </div>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Accuracy</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>ROC-AUC</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(clsAll).map(([name, m]) => (
                    <tr key={name} style={{ fontWeight: name === detail.selected_classifier ? 700 : 400 }}>
                      <td className="mono">
                        {name} {name === detail.selected_classifier && <span className="badge badge-info">Selected</span>}
                      </td>
                      <td className="mono">{(m.directional_accuracy * 100).toFixed(1)}%</td>
                      <td className="mono">{m.precision}</td>
                      <td className="mono">{m.recall}</td>
                      <td className="mono">{m.f1_score}</td>
                      <td className="mono">{m.roc_auc}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card">
            <div className="card-title">
              <span>{symbol} — Candidate Regressors & Confusion Matrix</span>
            </div>
            <div className="table-scroll" style={{ marginBottom: 14 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Regressor</th>
                    <th>MAE</th>
                    <th>RMSE</th>
                    <th>MAPE</th>
                    <th>Skill vs Naive</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(regAll).map(([name, m]) => (
                    <tr key={name} style={{ fontWeight: name === detail.selected_regressor ? 700 : 400 }}>
                      <td className="mono">
                        {name} {name === detail.selected_regressor && <span className="badge badge-info">Selected</span>}
                      </td>
                      <td className="mono">{m.mae}</td>
                      <td className="mono">{m.rmse}</td>
                      <td className="mono">{m.mape_pct}%</td>
                      <td className={`mono ${m.skill_vs_naive_mae_pct >= 0 ? "up" : "down"}`}>
                        {m.skill_vs_naive_mae_pct >= 0 ? "+" : ""}{m.skill_vs_naive_mae_pct}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div style={{ fontSize: "0.85rem" }}>
              <strong>Selected Classifier Confusion Matrix (Test Set):</strong>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginTop: 8, maxWidth: 340 }}>
                <div className="card" style={{ padding: 10 }}>
                  <div className="muted">True Down / Pred Down (TN)</div>
                  <div className="mono" style={{ fontSize: "1.2rem", fontWeight: 700 }}>{cm[0][0]}</div>
                </div>
                <div className="card" style={{ padding: 10 }}>
                  <div className="muted">True Down / Pred Up (FP)</div>
                  <div className="mono" style={{ fontSize: "1.2rem", fontWeight: 700 }}>{cm[0][1]}</div>
                </div>
                <div className="card" style={{ padding: 10 }}>
                  <div className="muted">True Up / Pred Down (FN)</div>
                  <div className="mono" style={{ fontSize: "1.2rem", fontWeight: 700 }}>{cm[1][0]}</div>
                </div>
                <div className="card" style={{ padding: 10 }}>
                  <div className="muted">True Up / Pred Up (TP)</div>
                  <div className="mono" style={{ fontSize: "1.2rem", fontWeight: 700 }}>{cm[1][1]}</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-title">
          <span>Cross-Asset Benchmark Summary ({horizon}-Day Horizon)</span>
          <span className="badge">{(leaderboard?.comparison || []).length} assets</span>
        </div>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Symbol</th>
                <th>Winner Classifier</th>
                <th>Test Acc.</th>
                <th>Baseline</th>
                <th>Skill (pp)</th>
                <th>F1</th>
                <th>ROC-AUC</th>
                <th>Test MAE</th>
                <th>Naive MAE</th>
              </tr>
            </thead>
            <tbody>
              {(leaderboard?.comparison || []).map((row) => (
                <tr key={row.symbol}>
                  <td className="mono" style={{ fontWeight: 700 }}>{row.symbol}</td>
                  <td className="mono">{row.selected_classifier}</td>
                  <td className="mono">{(row.directional_accuracy * 100).toFixed(1)}%</td>
                  <td className="mono">{(row.baseline_accuracy * 100).toFixed(1)}%</td>
                  <td className={`mono ${row.skill_vs_baseline_pct >= 0 ? "up" : "down"}`}>
                    {row.skill_vs_baseline_pct >= 0 ? "+" : ""}{row.skill_vs_baseline_pct}
                  </td>
                  <td className="mono">{row.f1_score}</td>
                  <td className="mono">{row.roc_auc}</td>
                  <td className="mono">{row.mae}</td>
                  <td className="mono">{row.naive_mae}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <DisclaimerBanner />
    </div>
  );
}
