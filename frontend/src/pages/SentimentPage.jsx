import React, { useEffect, useState } from "react";
import Plot from "../components/Plot";
import { plotConfig, useChartTheme } from "../components/ui/chartTheme";
import { DisclaimerBanner, ErrorState, LoadingState } from "../components/ui/StateBlocks";
import { analyzeCustomSentiment, getStocks, getSymbolSentiment } from "../services/api";

export default function SentimentPage() {
  const [stocks, setStocks] = useState([]);
  const [symbol, setSymbol] = useState("TCS");
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [customText, setCustomText] = useState(
    "Quarterly profit beats estimates with strong cloud deal growth, though management notes margin headwinds."
  );
  const [customRes, setCustomRes] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const t = useChartTheme();

  useEffect(() => {
    getStocks().then((r) => setStocks(r.stocks || [])).catch(() => {});
  }, []);

  const load = async (sym) => {
    setLoading(true);
    setError("");
    try {
      const res = await getSymbolSentiment(sym);
      setData(res);
    } catch (err) {
      setError(err.response?.data?.error || err.message || "Could not load sentiment analysis.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load(symbol);
  }, [symbol]);

  const handleAnalyzeCustom = async (e) => {
    e.preventDefault();
    if (!customText.trim()) return;
    setAnalyzing(true);
    try {
      const res = await analyzeCustomSentiment(customText);
      setCustomRes(res);
    } catch {
      setCustomRes(null);
    } finally {
      setAnalyzing(false);
    }
  };

  const summary = data?.sentiment_summary || {};
  const dist = summary.sentiment_distribution || {};
  const histDist = summary.historical_distribution || [];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Financial Sentiment Analysis</h1>
          <p>
            Lightweight word-boundary financial lexicon with negation handling, historical distribution, and
            curated offline headline archive.
          </p>
        </div>
        <select className="select" value={symbol} onChange={(e) => setSymbol(e.target.value)} aria-label="Select symbol">
          {stocks.map((s) => (
            <option key={s.symbol} value={s.symbol}>{s.symbol} — {s.name}</option>
          ))}
        </select>
      </div>

      {loading && <LoadingState label={`Analyzing financial sentiment for ${symbol}...`} />}
      {!loading && error && <ErrorState message={error} onRetry={() => load(symbol)} />}

      {!loading && !error && data && (
        <>
          <div className="grid-4" style={{ marginBottom: 18 }}>
            <div className="card">
              <div className="kpi-label">Overall Sentiment</div>
              <div className="kpi-value" style={{ textTransform: "capitalize" }}>{summary.overall_sentiment}</div>
              <div className="kpi-sub">Mode: {data.mode}</div>
            </div>
            <div className="card">
              <div className="kpi-label">Sentiment Index</div>
              <div className="kpi-value">{summary.sentiment_index}</div>
              <div className="kpi-sub">Range -1.0 (bearish) to +1.0 (bullish)</div>
            </div>
            <div className="card">
              <div className="kpi-label">Average Confidence</div>
              <div className="kpi-value">{((summary.average_confidence || 0) * 100).toFixed(1)}%</div>
              <div className="kpi-sub">{summary.total_articles} evaluated items</div>
            </div>
            <div className="card">
              <div className="kpi-label">Distribution (Pos / Neu / Neg)</div>
              <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
                {dist.positive || 0} / {dist.neutral || 0} / {dist.negative || 0}
              </div>
              <div className="kpi-sub">Method: {summary.method}</div>
            </div>
          </div>

          <div className="grid-2" style={{ marginBottom: 18 }}>
            <div className="card">
              <h3 className="card-title">Historical Sentiment Score Distribution</h3>
              <Plot
                data={[
                  {
                    type: "bar",
                    x: histDist.map((d) => d.date),
                    y: histDist.map((d) => d.mean_score),
                    marker: { color: histDist.map((d) => (d.mean_score >= 0 ? t.success : t.danger)) },
                  },
                ]}
                layout={t.layout({
                  height: 280,
                  showlegend: false,
                  yaxis: { title: { text: "Mean Score" }, range: [-1, 1], gridcolor: t.grid },
                  xaxis: { type: "category" },
                })}
                config={plotConfig}
                useResizeHandler
                style={{ width: "100%" }}
              />
            </div>

            <div className="card">
              <h3 className="card-title">Interactive Financial Text Analyzer</h3>
              <form onSubmit={handleAnalyzeCustom}>
                <textarea
                  className="textarea"
                  rows={3}
                  style={{ width: "100%", marginBottom: 10 }}
                  value={customText}
                  onChange={(e) => setCustomText(e.target.value)}
                  aria-label="Financial text to analyze"
                />
                <button type="submit" className="btn btn-primary" disabled={analyzing}>
                  {analyzing ? "Analyzing..." : "Score Financial Text"}
                </button>
              </form>
              {customRes && (
                <div style={{ marginTop: 14, paddingTop: 12, borderTop: "1px solid var(--border)" }}>
                  <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
                    <span
                      className={`badge ${
                        customRes.sentiment === "positive"
                          ? "badge-success"
                          : customRes.sentiment === "negative"
                          ? "badge-danger"
                          : "badge-warning"
                      }`}
                    >
                      {customRes.sentiment.toUpperCase()}
                    </span>
                    <span className="mono">Score: {customRes.score}</span>
                    <span className="mono">Confidence: {(customRes.confidence * 100).toFixed(1)}%</span>
                  </div>
                  <div className="muted" style={{ fontSize: "0.82rem", marginTop: 6 }}>
                    Matched terms:{" "}
                    {(customRes.matched_terms || [])
                      .map((m) => `${m.negated ? "NOT " : ""}${m.term} (${m.contribution >= 0 ? "+" : ""}${m.contribution})`)
                      .join(", ") || "none"}
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="card" style={{ marginBottom: 18 }}>
            <h3 className="card-title">Analyzed Market Headlines ({data.articles?.length || 0})</h3>
            {(data.articles || []).map((a, idx) => (
              <div key={idx} style={{ padding: "10px 0", borderBottom: "1px solid var(--border)", display: "flex", justifyContent: "space-between", gap: 12 }}>
                <div>
                  <strong>{a.title}</strong>
                  <div className="muted" style={{ fontSize: "0.82rem" }}>
                    {typeof a.source === "string" ? a.source : a.source?.name} · {a.date || a.publishedAt}
                  </div>
                </div>
                <div style={{ textAlign: "right", flexShrink: 0 }}>
                  <span className={`badge ${a.sentiment === "positive" ? "badge-success" : a.sentiment === "negative" ? "badge-danger" : "badge-warning"}`}>
                    {a.sentiment} ({((a.sentiment_confidence || 0) * 100).toFixed(0)}%)
                  </span>
                </div>
              </div>
            ))}
          </div>

          <div className="card">
            <h3 className="card-title">Sentiment Classification Limitations</h3>
            <ul style={{ margin: 0, paddingLeft: 20, color: "var(--text-2)", fontSize: "0.9rem" }}>
              {(summary.limitations || []).map((lim, i) => <li key={i}>{lim}</li>)}
            </ul>
          </div>

          <DisclaimerBanner />
        </>
      )}
    </div>
  );
}
