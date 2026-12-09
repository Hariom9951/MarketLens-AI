# MarketLens AI — Explainable Financial Forecasting & Market Intelligence Platform

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://marketlens-ai-pewu.onrender.com/)

**Live Application:** [https://marketlens-ai-pewu.onrender.com/](https://marketlens-ai-pewu.onrender.com/) *(Render free-tier hosting may experience cold starts after inactivity).*

**MarketLens AI** is an educational, full-stack financial analytics, machine learning forecasting, explainable AI, and document-grounded research assistant platform engineered for **Indian (NSE/BSE, NIFTY 50, SENSEX) and international (S&P 500, AAPL, MSFT) markets**—designed to operate completely free without paid API keys, GPUs, or commercial databases under a **512 MB RAM** deployment budget.

> **Upstream Attribution:** Developed and extended by **Hariom** from the MIT-licensed open-source baseline [`SrigadaAkshayKumar/stock`](https://github.com/SrigadaAkshayKumar/stock) (Copyright © 2025 Srigada Akshay Kumar). See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for a clear breakdown of retained vs. original engineering work, and [LICENSE](LICENSE) for full license terms.

> **Educational Disclaimer:** MarketLens AI is strictly for educational research and portfolio demonstration. Forecasts are probabilistic, derived from historical OHLCV data, and do **not** constitute investment advice, brokerage integration, or return guarantees.

---

## Key Capabilities

| Workspace / Module | What It Does |
|---|---|
| **Overview Dashboard** | Market universe explorer across 21 NSE/BSE equities, Indian indices (`NIFTY50`, `SENSEX`), and US benchmarks (`SP500`, `AAPL`, `MSFT`). |
| **Historical Market Explorer** | Interactive OHLCV charts, Bollinger Bands, SMA/EMA, RSI-14, MACD, quantitative risk metrics (VaR, CVaR, Max Drawdown, Sharpe, Sortino), and PDF export. |
| **Experimental Forecasting** | Offline-trained 1-day & 5-day directional probabilities, point price forecasts, 90% residual uncertainty bands, and volatility estimates. |
| **Model Comparison** | Chronological out-of-sample benchmarking across `LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `LinearRegression`, `Ridge`, and naive baselines (`MajorityClass`, `RandomWalk`). |
| **Explainable AI (XAI)** | Out-of-sample permutation importance, native weights, local per-prediction feature attributions, volatility-regime error analysis, and largest historical misses. |
| **Financial Sentiment Lab** | Word-boundary financial lexicon with negation handling, historical sentiment distribution, benchmark evaluation, interactive text scoring, and optional offline FinBERT module. |
| **Research Assistant** | Zero-paid-API document-grounded extractive QA using hybrid SQLite FTS5 + TF-IDF cosine retrieval, `[1]`/`[2]` citations, and explicit insufficient-evidence handling. |
| **Data & Methodology** | Live SQLite `data_freshness` quality audit (deduplication, causal imputation, date ranges, sources) and leakage-prevention documentation. |

---

## System Architecture

```mermaid
flowchart LR
    U["User Browser"] -->|"Same-Origin HTTPS"| SPA["React 19 SPA (frontend/build)"]
    SPA -->|"REST API (/api/*, /health)"| API["Flask + Gunicorn (1 worker, 4 threads)"]
    API --> CACHE["Bounded LRU/TTL Cache"]
    API --> DB["SQLite MarketDataRepository (data/marketlens.db)"]
    API --> ML["Lazy InferenceEngine (models/artifacts/*.joblib)"]
    API --> QA["ResearchAssistant (SQLite FTS5 + TF-IDF)"]
    API --> SENT["FinancialSentimentAnalyzer"]
```

Detailed diagrams (Data Pipeline, Chronological ML Validation, Sequence Flows, and CI/CD) live in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Repository Structure

```text
MarketLens-AI/
├── frontend/                   # Redesigned React 19 UI (9 workspaces, dark/light themes)
├── backend/                    # Flask REST API, validation, rate limiting, SQLite runtime store
├── data/                       # Financial OHLCV pipeline, catalog.json, marketlens.db, knowledge docs
├── ml/                         # Causal features, baselines, offline trainer, lazy inference, XAI
├── models/                     # 42 compact .joblib artifacts (6.59 MB) + evaluation_report.json
├── analytics/                  # Technical indicators, risk metrics, lexicon sentiment & offline FinBERT
├── research_assistant/         # Corpus chunker, SQLite FTS5 + TF-IDF retriever, extractive QA, Ollama hook
├── scripts/                    # Offline data ingestion (ingest_data.py) & static demo exporter
├── tests/                      # Unit, API integration, data leakage, research QA, & memory tests
├── .github/workflows/          # ci.yml (lint, pytest, Docker smoke, GHCR) & pages.yml (static demo)
├── Dockerfile                  # 3-stage single-container production build (<=512 MB RAM)
├── docker-compose.yml          # Single-command local container launch
├── requirements-runtime.txt    # Lean runtime dependencies (no PyTorch/TF/Anthropic/Redis)
├── requirements-train.txt      # Offline ML training & optional XGBoost/LightGBM/SHAP/yfinance
├── requirements-dev.txt        # Pytest & Ruff
├── AUDIT.md                    # Complete baseline repository audit
├── ARCHITECTURE.md             # System, data, ML, and CI/CD architecture
├── CONTRIBUTIONS.md            # Explicit upstream attribution & Hariom's contributions
├── MODEL_CARD.md               # Model methodology, held-out results, and limitations
├── TEST_REPORT.md              # Verified test results and measured memory consumption
├── DEPLOYMENT.md               # Step-by-step GHCR + Free Render deployment guide
└── INTERVIEW_PREPARATION.md    # Beginner-friendly interview walkthroughs
```

---

## ML Methodology & Genuine Evaluation Results

Every model is trained offline via `ml/trainer.py` using **23 strictly causal features** and evaluated on a **chronological 70% Train / 15% Validation / 15% Test split** separated by a `gap = horizon` buffer to prevent look-ahead leakage:

- **Aggregate (42 models across 21 financial instruments — 16 equities, two Indian indices, and three international instruments — × 1d & 5d horizons):**
  - Mean Held-Out Test Directional Accuracy: **`50.87%`** vs. Mean Majority Baseline: **`51.59%`**
  - Mean Price MAE Skill vs. Zero-Return Random Walk: **`-1.12%`**
  - Mean Empirical 90% Interval Test Coverage (validation-calibrated): **`83.07%`**
- Full per-symbol results (both models that outperform and underperform naive baselines) are reported honestly in [MODEL_CARD.md](MODEL_CARD.md) and `models/evaluation_report.json`.

---

## REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | `GET` | Liveness, offline readiness, loaded artifact count, zero-paid-API status |
| `/api/stocks` | `GET` | Catalog of 21 supported Indian & international instruments |
| `/api/data-status` | `GET` | SQLite ingestion freshness & data-quality audit table |
| `/api/history?symbol=TCS&period=1y` | `GET` | Historical OHLCV series + data source & timestamp |
| `/api/forecast?symbol=TCS&horizon=5` | `GET` | Experimental 1d/5d forecast, 90% price interval, backtest & local drivers |
| `/api/model-info` | `GET` | Schema version, aggregate metrics, and model limitations |
| `/api/model-comparison?symbol=TCS&horizon=5` | `GET` | Out-of-sample comparison across all classifiers, regressors, and baselines |
| `/api/explainability?symbol=TCS&horizon=5` | `GET` | Global permutation importance, local drivers, and volatility error regimes |
| `/api/sentiment?symbol=TCS` | `GET` / `POST` | Symbol headline sentiment or custom text sentiment scoring (`{"text": "..."}`) |
| `/api/research` | `POST` | Document-grounded extractive QA (`{"question": "...", "symbol": "TCS"}`) |
| `/api/stock/<symbol>/report.pdf` | `GET` | Downloadable 14-section PDF research report |

---

## Local Setup & Development

### 1. Backend & Offline Pipelines
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt

# Optional: refresh SQLite datasets or retrain models
python scripts/ingest_data.py
python ml/trainer.py --horizons 1 5

# Run backend server (serves API on :10000 and frontend/build if compiled)
python backend/app.py
```

### 2. Frontend Development
```bash
cd frontend
npm ci --legacy-peer-deps
REACT_APP_API_URL=http://localhost:10000 npm start
```

### 3. Single-Command Docker Run
```bash
docker compose up --build
# Open http://localhost:10000
```

---

## Testing & Resource Verification

```bash
# Lint & Python unit / API / data-leakage / resource tests (19/19 passed)
ruff check data ml analytics research_assistant backend/app.py backend/core backend/routes backend/repositories backend/services backend/utils scripts tests
pytest -v tests

# Frontend build & Jest test
cd frontend && CI=true npm run build && CI=true npm test -- --watchAll=false
```

Measured local server footprint (`WorkingSetSize` across 7 symbols + FTS5/TF-IDF + sentiment): **`179.76 MB` RSS** (see [TEST_REPORT.md](TEST_REPORT.md) for full details and local Docker daemon notes).

---

## Deployment (GitHub Actions → GHCR → Render)

**Live Demo:** [https://marketlens-ai-pewu.onrender.com/](https://marketlens-ai-pewu.onrender.com/) *(Render free-tier web services spin down after inactivity and may experience cold starts on initial requests).*

1. **GitHub Repository (`main` branch):** `https://github.com/Hariom9951/MarketLens-AI.git`
2. **GitHub Actions CI/CD (`.github/workflows/ci.yml`):** Runs `ruff` linting, `pytest` (19 unit, API, data-leakage, research QA, and resource tests), frontend Jest tests & production build, a `linux/amd64` Docker smoke test under `--memory=512m`, and publishes `ghcr.io/hariom9951/marketlens-ai:latest` (plus `sha-<commit>`) using `GITHUB_TOKEN`.
3. **GitHub Container Registry (GHCR):** Public container image `ghcr.io/hariom9951/marketlens-ai:latest`.
4. **Render Free Web Service:** Pulls the public GHCR image directly, binds to `0.0.0.0:$PORT`, passes `/health` readiness checks, and serves both the React SPA and Flask REST APIs from a single container.
5. Full setup details, free-tier constraints, optional `RENDER_DEPLOY_HOOK`, and optional GitHub Pages static fallback are documented in [DEPLOYMENT.md](DEPLOYMENT.md).

### Status Matrix
- **Implemented & Locally Verified:** Modular Python backend & data pipeline (21 instruments), 42 validation-calibrated ML artifacts, extractive QA research assistant, sentiment lab, 9-page React UI (`npm run build` + `npm test`), `ruff` + `pytest` suite, and local Flask HTTP smoke test (`179.76 MB` RSS).
- **CI-Verified & Published (GHCR):** Automated GitHub Actions checks, `linux/amd64` 512 MB Docker build & smoke test, and image publishing to `ghcr.io/hariom9951/marketlens-ai:latest`.
- **Live Deployment (Render Free Tier):** Running at [https://marketlens-ai-pewu.onrender.com/](https://marketlens-ai-pewu.onrender.com/) (subject to Render free-tier cold starts after idle periods).

---

## License

Licensed under the **MIT License** — see [LICENSE](LICENSE). Original copyright `(c) 2025 Srigada Akshay Kumar` is preserved alongside extensions by Hariom.
