import React, { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  LuArrowRight,
  LuBot,
  LuBrainCircuit,
  LuDatabase,
  LuEye,
  LuGauge,
  LuLayers,
  LuMessageSquareText,
} from "react-icons/lu";
import { getModelInfo, getStocks } from "../services/api";
import { DisclaimerBanner, ErrorState, LoadingState } from "../components/ui/StateBlocks";

const CATEGORIES = ["All", "Index", "NSE/BSE Equity", "International Equity"];

export default function OverviewPage() {
  const [stocks, setStocks] = useState([]);
  const [modelInfo, setModelInfo] = useState(null);
  const [category, setCategory] = useState("All");
  const [search, setSearch] = useState("");
  const [isStatic, setIsStatic] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const load = async () => {
    setLoading(true);
    setError("");
    try {
      const [sRes, mRes] = await Promise.all([getStocks(), getModelInfo()]);
      setStocks(sRes.stocks || []);
      setIsStatic(Boolean(sRes.isStaticFallback));
      setModelInfo(mRes);
    } catch (err) {
      setError(err.response?.data?.error || err.message || "Failed to reach MarketLens AI API.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return stocks.filter((s) => {
      if (category !== "All" && s.category !== category) return false;
      if (!q) return true;
      return (
        s.symbol.toLowerCase().includes(q) ||
        s.name.toLowerCase().includes(q) ||
        (s.sector || "").toLowerCase().includes(q)
      );
    });
  }, [stocks, category, search]);

  if (loading) return <LoadingState label="Loading MarketLens AI platform overview..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  const agg = modelInfo?.aggregate || {};

  return (
    <div>
      <div className="page-header">
        <div>
          <span className="badge badge-info" style={{ marginBottom: 8 }}>
            {isStatic ? "Static Snapshot Mode" : "Live SQLite + Pretrained ML Backend"}
          </span>
          <h1>MarketLens AI — Intelligence Dashboard</h1>
          <p>
            Explainable financial forecasting, chronological model benchmarking, sentiment analytics, and
            document-grounded research QA across Indian & international markets.
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <Link to="/explorer?symbol=NIFTY50" className="btn btn-primary">
            Explore NIFTY 50 <LuArrowRight />
          </Link>
          <Link to="/assistant" className="btn">
            Ask Research Assistant
          </Link>
        </div>
      </div>

      <div className="grid-4" style={{ marginBottom: 22 }}>
        <div className="card">
          <div className="kpi-label">Covered Instruments</div>
          <div className="kpi-value">{stocks.length}</div>
          <div className="kpi-sub">NSE/BSE equities, NIFTY 50, SENSEX, S&P 500, AAPL, MSFT</div>
        </div>
        <div className="card">
          <div className="kpi-label">Pretrained Artifacts</div>
          <div className="kpi-value">{agg.total_models_trained ?? 0}</div>
          <div className="kpi-sub">1-day & 5-day compact models (.joblib)</div>
        </div>
        <div className="card">
          <div className="kpi-label">Mean Out-of-Sample Acc.</div>
          <div className="kpi-value">
            {agg.mean_test_directional_accuracy != null
              ? `${(agg.mean_test_directional_accuracy * 100).toFixed(1)}%`
              : "N/A"}
          </div>
          <div className="kpi-sub">
            Baseline:{" "}
            {agg.mean_baseline_majority_accuracy != null
              ? `${(agg.mean_baseline_majority_accuracy * 100).toFixed(1)}%`
              : "N/A"}{" "}
            (chronological holdout)
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Runtime Architecture</div>
          <div className="kpi-value" style={{ fontSize: "1.2rem" }}>Zero Paid APIs</div>
          <div className="kpi-sub">SQLite + TF-IDF/FTS5 + Lazy ML (&lt;512 MB RAM)</div>
        </div>
      </div>

      <div className="grid-3" style={{ marginBottom: 24 }}>
        <Link to="/forecasting" className="card" style={{ color: "inherit", textDecoration: "none" }}>
          <h3 className="card-title">
            <span><LuBrainCircuit /> Experimental Forecasting</span>
            <LuArrowRight />
          </h3>
          <p className="muted" style={{ margin: 0, fontSize: "0.88rem" }}>
            1-day & 5-day directional probabilities, 90% price intervals, and volatility forecasts.
          </p>
        </Link>
        <Link to="/explainability" className="card" style={{ color: "inherit", textDecoration: "none" }}>
          <h3 className="card-title">
            <span><LuEye /> Explainable AI (XAI)</span>
            <LuArrowRight />
          </h3>
          <p className="muted" style={{ margin: 0, fontSize: "0.88rem" }}>
            Permutation importance, local feature attributions, and volatility-regime error analysis.
          </p>
        </Link>
        <Link to="/models" className="card" style={{ color: "inherit", textDecoration: "none" }}>
          <h3 className="card-title">
            <span><LuLayers /> Model Comparison</span>
            <LuArrowRight />
          </h3>
          <p className="muted" style={{ margin: 0, fontSize: "0.88rem" }}>
            Compare Logistic Regression, Random Forest, HistGB, Ridge, and Naive Baselines.
          </p>
        </Link>
        <Link to="/sentiment" className="card" style={{ color: "inherit", textDecoration: "none" }}>
          <h3 className="card-title">
            <span><LuMessageSquareText /> Sentiment Lab</span>
            <LuArrowRight />
          </h3>
          <p className="muted" style={{ margin: 0, fontSize: "0.88rem" }}>
            Calibrated financial lexicon with negation handling, historical timeline, and live text tester.
          </p>
        </Link>
        <Link to="/assistant" className="card" style={{ color: "inherit", textDecoration: "none" }}>
          <h3 className="card-title">
            <span><LuBot /> Financial Research Assistant</span>
            <LuArrowRight />
          </h3>
          <p className="muted" style={{ margin: 0, fontSize: "0.88rem" }}>
            Hybrid SQLite FTS5 + TF-IDF extractive QA with exact passage citations and insufficient-evidence guard.
          </p>
        </Link>
        <Link to="/methodology" className="card" style={{ color: "inherit", textDecoration: "none" }}>
          <h3 className="card-title">
            <span><LuDatabase /> Data & Methodology</span>
            <LuArrowRight />
          </h3>
          <p className="muted" style={{ margin: 0, fontSize: "0.88rem" }}>
            Data freshness audit, schema validation stats, causal features, and leakage prevention.
          </p>
        </Link>
      </div>

      <section className="card">
        <div className="card-title" style={{ flexWrap: "wrap" }}>
          <span><LuGauge /> Market Universe ({filtered.length} assets)</span>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <input
              type="search"
              className="input"
              placeholder="Filter ticker, company, sector..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              aria-label="Filter instruments"
            />
            {CATEGORIES.map((cat) => (
              <button
                key={cat}
                type="button"
                className={`btn ${category === cat ? "btn-primary" : ""}`}
                style={{ padding: "6px 10px", fontSize: "0.8rem" }}
                onClick={() => setCategory(cat)}
              >
                {cat}
              </button>
            ))}
          </div>
        </div>

        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Symbol</th>
                <th>Name</th>
                <th>Category</th>
                <th>Exchange</th>
                <th>Rows</th>
                <th>Date Range</th>
                <th>Source</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((s) => (
                <tr key={s.symbol}>
                  <td className="mono" style={{ fontWeight: 700 }}>{s.symbol}</td>
                  <td>{s.name}</td>
                  <td><span className="badge">{s.category}</span></td>
                  <td>{s.exchange}</td>
                  <td className="mono">{s.valid_rows}</td>
                  <td className="mono">{s.date_start} → {s.date_end}</td>
                  <td className="muted" style={{ fontSize: "0.8rem" }}>{s.source}</td>
                  <td>
                    <Link to={`/explorer?symbol=${encodeURIComponent(s.symbol)}`} className="btn" style={{ padding: "4px 10px", fontSize: "0.8rem" }}>
                      Analyze
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <DisclaimerBanner />
    </div>
  );
}
