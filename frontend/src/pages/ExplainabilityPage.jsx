import React, { useEffect, useState } from "react";
import Plot from "../components/Plot";
import { plotConfig, useChartTheme } from "../components/ui/chartTheme";
import SymbolBar from "../components/ui/SymbolBar";
import { DisclaimerBanner, ErrorState, LoadingState } from "../components/ui/StateBlocks";
import { getExplainability, getStocks } from "../services/api";

export default function ExplainabilityPage() {
  const [stocks, setStocks] = useState([]);
  const [symbol, setSymbol] = useState("TCS");
  const [horizon, setHorizon] = useState(5);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const t = useChartTheme();

  useEffect(() => {
    getStocks().then((r) => setStocks(r.stocks || [])).catch(() => {});
  }, []);

  const load = async (sym, h) => {
    setLoading(true);
    setError("");
    try {
      const res = await getExplainability(sym, h);
      setData(res);
    } catch (err) {
      setError(err.response?.data?.error || err.message || "Could not load explainability data.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load(symbol, horizon);
  }, [symbol, horizon]);

  const clsFeatures = (data?.global_importance?.classifier_global_importance?.features || []).slice(0, 12);
  const localDrivers = data?.local_explanation?.top_drivers || [];
  const errAnalysis = data?.global_importance?.error_analysis || {};
  const regimes = errAnalysis.regime_breakdown || {};

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Explainable AI (XAI) & Error Diagnostics</h1>
          <p>
            Global permutation importance, local per-prediction feature attributions, and volatility-regime error
            analysis.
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

      {loading && <LoadingState label={`Computing explainability breakdown for ${symbol}...`} />}
      {!loading && error && <ErrorState message={error} onRetry={() => load(symbol, horizon)} />}

      {!loading && !error && data && (
        <>
          <div className="grid-2" style={{ marginBottom: 18 }}>
            <div className="card">
              <div className="card-title">
                <span>Global Feature Importance ({data.selected_classifier})</span>
                <span className="badge">Permutation + Native</span>
              </div>
              <Plot
                data={[
                  {
                    type: "bar",
                    orientation: "h",
                    y: [...clsFeatures].reverse().map((f) => f.label),
                    x: [...clsFeatures].reverse().map((f) => f.permutation_importance),
                    name: "Permutation Importance",
                    marker: { color: t.line },
                  },
                  {
                    type: "bar",
                    orientation: "h",
                    y: [...clsFeatures].reverse().map((f) => f.label),
                    x: [...clsFeatures].reverse().map((f) => f.native_importance),
                    name: "Native Weight",
                    marker: { color: t.purple },
                  },
                ]}
                layout={t.layout({
                  height: 390,
                  margin: { l: 170, r: 20, t: 10, b: 40 },
                  barmode: "group",
                  yaxis: { automargin: true },
                  xaxis: { title: { text: "Importance Score" }, gridcolor: t.grid },
                })}
                config={plotConfig}
                useResizeHandler
                style={{ width: "100%" }}
              />
            </div>

            <div className="card">
              <div className="card-title">
                <span>Local Attribution for Latest Forecast</span>
                <span className="badge mono">{data.local_explanation?.direction_method}</span>
              </div>
              <Plot
                data={[
                  {
                    type: "bar",
                    orientation: "h",
                    y: [...localDrivers].reverse().map((d) => d.label),
                    x: [...localDrivers].reverse().map((d) => d.direction_contribution),
                    marker: {
                      color: [...localDrivers]
                        .reverse()
                        .map((d) => (d.direction_contribution >= 0 ? t.success : t.danger)),
                    },
                  },
                ]}
                layout={t.layout({
                  height: 390,
                  margin: { l: 170, r: 20, t: 10, b: 40 },
                  showlegend: false,
                  xaxis: { title: { text: "Directional Contribution (+ Bullish / - Bearish)" }, gridcolor: t.grid },
                })}
                config={plotConfig}
                useResizeHandler
                style={{ width: "100%" }}
              />
            </div>
          </div>

          <div className="grid-2" style={{ marginBottom: 18 }}>
            <div className="card">
              <h3 className="card-title">Error Analysis Across Volatility Regimes</h3>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Regime</th>
                    <th>Test Samples</th>
                    <th>MAE</th>
                    <th>MAPE (%)</th>
                    <th>Dir. Accuracy</th>
                  </tr>
                </thead>
                <tbody>
                  {["low_volatility", "high_volatility"].map((k) => {
                    const r = regimes[k] || {};
                    return (
                      <tr key={k}>
                        <td>{k === "low_volatility" ? "Low Volatility Regime" : "High Volatility Regime"}</td>
                        <td className="mono">{r.n_samples ?? 0}</td>
                        <td className="mono">{r.mae ?? "N/A"}</td>
                        <td className="mono">{r.mape_pct != null ? `${r.mape_pct}%` : "N/A"}</td>
                        <td className="mono">
                          {r.directional_accuracy != null ? `${(r.directional_accuracy * 100).toFixed(1)}%` : "N/A"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="card">
              <h3 className="card-title">Largest Historical Test Misses</h3>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th>Actual</th>
                      <th>Predicted</th>
                      <th>Error (%)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(errAnalysis.largest_misses || []).map((m) => (
                      <tr key={m.date}>
                        <td className="mono">{m.date}</td>
                        <td className="mono">{m.actual_price}</td>
                        <td className="mono">{m.predicted_price}</td>
                        <td className="mono down">{m.pct_error}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <DisclaimerBanner />
        </>
      )}
    </div>
  );
}
