import React, { useEffect, useState } from "react";
import { useParams, useSearchParams } from "react-router-dom";
import { LuDownload } from "react-icons/lu";
import Plot from "../components/Plot";
import { plotConfig, useChartTheme } from "../components/ui/chartTheme";
import SymbolBar from "../components/ui/SymbolBar";
import { DisclaimerBanner, EmptyState, ErrorState, LoadingState } from "../components/ui/StateBlocks";
import { getHistory, getIndicators, getRisk, getStocks, reportDownloadUrl } from "../services/api";

export default function ExplorerPage() {
  const { ticker } = useParams();
  const [searchParams, setSearchParams] = useSearchParams();
  const initialSym = (ticker || searchParams.get("symbol") || "TCS").toUpperCase().split(".")[0];

  const [stocks, setStocks] = useState([]);
  const [symbol, setSymbol] = useState(initialSym);
  const [period, setPeriod] = useState("1y");
  const [history, setHistory] = useState(null);
  const [indicators, setIndicators] = useState(null);
  const [risk, setRisk] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const t = useChartTheme();

  useEffect(() => {
    getStocks().then((r) => setStocks(r.stocks || [])).catch(() => {});
  }, []);

  const loadData = async (sym, per) => {
    setLoading(true);
    setError("");
    try {
      const [h, ind, rsk] = await Promise.all([
        getHistory(sym, per),
        getIndicators(sym).catch(() => null),
        getRisk(sym).catch(() => null),
      ]);
      setHistory(h);
      setIndicators(ind);
      setRisk(rsk);
    } catch (err) {
      setError(err.response?.data?.error || err.message || "Could not load historical data.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData(symbol, period);
  }, [symbol, period]);

  const handleSymbolChange = (nextSym) => {
    setSymbol(nextSym);
    setSearchParams({ symbol: nextSym });
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Historical Market Explorer</h1>
          <p>Interactive OHLCV price trends, technical indicators, and quantitative risk diagnostics.</p>
        </div>
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
          <SymbolBar
            stocks={stocks}
            symbol={symbol}
            onSymbolChange={handleSymbolChange}
            period={period}
            onPeriodChange={setPeriod}
          />
          <a href={reportDownloadUrl(symbol)} className="btn" target="_blank" rel="noopener noreferrer">
            <LuDownload /> PDF Report
          </a>
        </div>
      </div>

      {loading && <LoadingState label={`Loading historical OHLCV & indicators for ${symbol}...`} />}
      {!loading && error && <ErrorState message={error} onRetry={() => loadData(symbol, period)} />}
      {!loading && !error && (!history || !history.dates?.length) && <EmptyState />}

      {!loading && !error && history?.dates?.length > 0 && (
        <>
          <div className="grid-4" style={{ marginBottom: 18 }}>
            <div className="card">
              <div className="kpi-label">Latest Close ({history.currency})</div>
              <div className="kpi-value">{history.close[history.close.length - 1]?.toLocaleString()}</div>
              <div className="kpi-sub">As of {history.dates[history.dates.length - 1]}</div>
            </div>
            <div className="card">
              <div className="kpi-label">RSI (14)</div>
              <div className="kpi-value">{indicators?.latest?.rsi_14 ?? "N/A"}</div>
              <div className="kpi-sub">Technical bias: {indicators?.technical_bias || "n/a"}</div>
            </div>
            <div className="card">
              <div className="kpi-label">1Y Annualized Volatility</div>
              <div className="kpi-value">
                {risk ? `${(risk.annualized_volatility * 100).toFixed(1)}%` : "N/A"}
              </div>
              <div className="kpi-sub">Risk level: {risk?.risk_level || "n/a"}</div>
            </div>
            <div className="card">
              <div className="kpi-label">1Y Max Drawdown</div>
              <div className="kpi-value down">
                {risk ? `${(risk.max_drawdown_1y * 100).toFixed(1)}%` : "N/A"}
              </div>
              <div className="kpi-sub">Source: {history.source}</div>
            </div>
          </div>

          <div className="card" style={{ marginBottom: 18 }}>
            <div className="card-title">
              <span>{history.name} ({history.symbol}) — Price & Volume ({period.toUpperCase()})</span>
              <span className="badge">Updated: {history.ingested_at || history.dates[history.dates.length - 1]}</span>
            </div>
            <Plot
              data={[
                {
                  x: history.dates,
                  y: history.close,
                  type: "scatter",
                  mode: "lines",
                  name: "Close Price",
                  line: { color: t.line, width: 2 },
                  fill: "tozeroy",
                  fillcolor: t.fill,
                },
              ]}
              layout={t.layout({
                height: 360,
                yaxis: { gridcolor: t.grid, tickformat: ",.2f" },
                xaxis: { gridcolor: "rgba(0,0,0,0)", type: "date" },
              })}
              config={plotConfig}
              useResizeHandler
              style={{ width: "100%" }}
            />
          </div>

          {indicators?.series && (
            <div className="card" style={{ marginBottom: 18 }}>
              <div className="card-title">
                <span>Technical Overlay (Bollinger Bands, SMA 20/50, RSI 14)</span>
                <span className="badge">{indicators.technical_bias}</span>
              </div>
              <Plot
                data={[
                  { x: indicators.series.dates, y: indicators.series.bb_upper, type: "scatter", mode: "lines", name: "BB Upper", line: { color: t.muted, dash: "dot", width: 1 } },
                  { x: indicators.series.dates, y: indicators.series.bb_lower, type: "scatter", mode: "lines", name: "BB Lower", line: { color: t.muted, dash: "dot", width: 1 }, fill: "tonexty", fillcolor: t.fill },
                  { x: indicators.series.dates, y: indicators.series.close, type: "scatter", mode: "lines", name: "Close", line: { color: t.line, width: 2 } },
                  { x: indicators.series.dates, y: indicators.series.sma_20, type: "scatter", mode: "lines", name: "SMA 20", line: { color: t.warning, width: 1.3 } },
                  { x: indicators.series.dates, y: indicators.series.sma_50, type: "scatter", mode: "lines", name: "SMA 50", line: { color: t.success, width: 1.3 } },
                  { x: indicators.series.dates, y: indicators.series.rsi_14, type: "scatter", mode: "lines", name: "RSI 14", yaxis: "y2", line: { color: t.purple, width: 1.4 } },
                ]}
                layout={t.layout({
                  height: 410,
                  yaxis: { title: { text: "Price" }, domain: [0.32, 1], gridcolor: t.grid },
                  yaxis2: { title: { text: "RSI" }, domain: [0, 0.22], range: [0, 100], gridcolor: t.grid, tickvals: [30, 70] },
                  xaxis: { type: "date", gridcolor: "rgba(0,0,0,0)" },
                })}
                config={plotConfig}
                useResizeHandler
                style={{ width: "100%" }}
              />
            </div>
          )}

          <div className="grid-2">
            <div className="card">
              <h3 className="card-title">Technical Signals</h3>
              {(indicators?.signals || []).map((sig, i) => (
                <div key={i} style={{ display: "flex", justifyContent: "space-between", padding: "8px 0", borderBottom: "1px solid var(--border)" }}>
                  <div>
                    <strong>{sig.indicator}</strong>
                    <div className="muted" style={{ fontSize: "0.84rem" }}>{sig.detail}</div>
                  </div>
                  <span className={`badge ${sig.signal === "bullish" ? "badge-success" : sig.signal === "bearish" ? "badge-danger" : "badge-warning"}`}>
                    {sig.signal}
                  </span>
                </div>
              ))}
            </div>

            <div className="card">
              <h3 className="card-title">Risk Diagnostics (1-Year Window)</h3>
              {risk ? (
                <ul style={{ margin: 0, paddingLeft: 18, color: "var(--text-2)", fontSize: "0.9rem" }}>
                  <li><strong>Sharpe Ratio (1Y):</strong> {risk.sharpe_ratio_1y} | <strong>Sortino:</strong> {risk.sortino_ratio_1y}</li>
                  <li><strong>1-Day 95% VaR:</strong> {(risk.var_95_1d * 100).toFixed(2)}% | <strong>CVaR:</strong> {(risk.cvar_95_1d * 100).toFixed(2)}%</li>
                  {risk.risk_factors.map((f, idx) => <li key={idx}>{f}</li>)}
                </ul>
              ) : (
                <p className="muted">Risk metrics unavailable.</p>
              )}
            </div>
          </div>

          <DisclaimerBanner />
        </>
      )}
    </div>
  );
}
