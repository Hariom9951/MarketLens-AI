import React from "react";
import { DisclaimerBanner } from "../components/ui/StateBlocks";

export default function AboutPage() {
  return (
    <div>
      <div className="page-header">
        <div>
          <h1>About MarketLens AI & Project Limitations</h1>
          <p>
            MarketLens AI — Explainable Financial Forecasting and AI-Powered Market Intelligence Platform, developed and
            extended by Hariom.
          </p>
        </div>
      </div>

      <div className="grid-2" style={{ marginBottom: 18 }}>
        <div className="card">
          <h3 className="card-title">Engineering Scope & Original Contributions</h3>
          <ul style={{ margin: 0, paddingLeft: 18, color: "var(--text-2)", fontSize: "0.9rem" }}>
            <li>Modularized codebase across `data/`, `ml/`, `analytics/`, `research_assistant/`, `backend/`, and `frontend/`.</li>
            <li>SQLite OHLCV pipeline covering 21 instruments (NSE/BSE equities, NIFTY 50, SENSEX, S&amp;P 500, AAPL, MSFT).</li>
            <li>Offline ML training & evaluation pipeline with chronological splits, gap isolation, and naive baselines.</li>
            <li>Explainable AI diagnostics: permutation importance, local feature attributions, and volatility error analysis.</li>
            <li>Zero-paid-API research assistant using SQLite FTS5 + TF-IDF extractive QA with explicit insufficient-evidence handling.</li>
            <li>Single-container multi-stage Docker build optimized for &lt;=512 MB RAM Render deployment via GHCR.</li>
          </ul>
        </div>

        <div className="card">
          <h3 className="card-title">Explicit Limitations & Attribution</h3>
          <ul style={{ margin: 0, paddingLeft: 18, color: "var(--text-2)", fontSize: "0.9rem" }}>
            <li><strong>Not financial advice:</strong> Educational and research demonstration only; no brokerage or real-money trading.</li>
            <li><strong>Forecasting uncertainty:</strong> Short-term equity direction has low signal-to-noise ratio; models frequently perform close to naive baselines.</li>
            <li><strong>Sentiment & QA:</strong> Deployed demo uses deterministic lexicon sentiment and extractive document QA rather than paid commercial LLMs.</li>
            <li><strong>Upstream attribution:</strong> Built by extending the MIT-licensed open-source baseline by Srigada Akshay Kumar (`SrigadaAkshayKumar/stock`), preserving original MIT license and copyright notices.</li>
          </ul>
        </div>
      </div>

      <DisclaimerBanner />
    </div>
  );
}
