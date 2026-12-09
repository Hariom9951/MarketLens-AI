import React, { useEffect, useState } from "react";
import { getDataStatus } from "../services/api";
import { DisclaimerBanner, ErrorState, LoadingState } from "../components/ui/StateBlocks";

export default function MethodologyPage() {
  const [status, setStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const load = async () => {
    setLoading(true);
    setError("");
    try {
      const data = await getDataStatus();
      setStatus(data);
    } catch (err) {
      setError(err.response?.data?.error || err.message || "Could not load data status.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (loading) return <LoadingState label="Loading dataset audit and methodology..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Dataset Quality & Forecasting Methodology</h1>
          <p>
            Full audit of bundled SQLite historical OHLCV datasets, causal feature engineering, and leakage-free
            chronological validation.
          </p>
        </div>
        <span className="badge badge-success">
          Offline Ready: {status?.total_instruments || 0} Validated Datasets
        </span>
      </div>

      <div className="grid-2" style={{ marginBottom: 18 }}>
        <div className="card">
          <h3 className="card-title">Data Engineering Pipeline</h3>
          <ul style={{ margin: 0, paddingLeft: 18, color: "var(--text-2)", fontSize: "0.9rem" }}>
            <li>Strict OHLCV schema validation (`Date`, `Open`, `High`, `Low`, `Close`, `Volume`).</li>
            <li>Chronological sorting before deduplication (`keep="last"`).</li>
            <li>Strictly causal missing-value handling (never backfills future prices into earlier timestamps).</li>
            <li>OHLC envelope consistency check (`High &gt;= max(O, C, L)`, `Low &lt;= min(O, C, H)`).</li>
            <li>Stored locally in `data/marketlens.db` (SQLite) with per-symbol freshness metadata.</li>
          </ul>
        </div>
        <div className="card">
          <h3 className="card-title">ML Validation & Leakage Prevention</h3>
          <ul style={{ margin: 0, paddingLeft: 18, color: "var(--text-2)", fontSize: "0.9rem" }}>
            <li>23 strictly causal features: lagged returns, SMA/EMA ratios, RSI-14, MACD, Bollinger %B/Width, ATR, volatility, volume z-score.</li>
            <li>Chronological Train (70%) / Validation (15%) / Test (15%) split separated by `gap = horizon` trading days.</li>
            <li>5-fold expanding-window `TimeSeriesSplit(gap=horizon)` inside Train+Validation only.</li>
            <li>All models benchmarked against Majority Class & Zero-Return Random Walk baselines.</li>
            <li>Compact `.joblib` artifacts pre-trained offline so runtime server RAM stays well below 512 MB.</li>
          </ul>
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <span>Bundled Dataset Freshness & Quality Audit</span>
          <span className="badge">SQLite `data_freshness`</span>
        </div>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Symbol</th>
                <th>Market</th>
                <th>Category</th>
                <th>Valid Rows</th>
                <th>Dups Removed</th>
                <th>Missing Filled</th>
                <th>Date Start</th>
                <th>Date End</th>
                <th>Source</th>
                <th>Ingested At</th>
              </tr>
            </thead>
            <tbody>
              {(status?.datasets || []).map((d) => (
                <tr key={d.symbol}>
                  <td className="mono" style={{ fontWeight: 700 }}>{d.symbol}</td>
                  <td>{d.market}</td>
                  <td>{d.category}</td>
                  <td className="mono">{d.valid_rows}</td>
                  <td className="mono">{d.duplicates_removed}</td>
                  <td className="mono">{d.missing_values_filled}</td>
                  <td className="mono">{d.date_start}</td>
                  <td className="mono">{d.date_end}</td>
                  <td style={{ fontSize: "0.8rem" }}>{d.source}</td>
                  <td className="mono" style={{ fontSize: "0.78rem" }}>{d.ingested_at}</td>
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
