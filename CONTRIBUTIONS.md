# Contributions & Upstream Attribution — MarketLens AI

**Project:** MarketLens AI — Explainable Financial Forecasting and AI-Powered Market Intelligence Platform  
**Developed and Extended by:** Hariom  
**Upstream Attribution:** Built by extending the MIT-licensed open-source repository `SrigadaAkshayKumar/stock` (Copyright © 2025 Srigada Akshay Kumar). All original copyright notices and the MIT License in [LICENSE](LICENSE) are preserved.

---

## 1. Inherited / Retained Foundations

The following concepts and baseline components were inherited from the upstream repository and adapted into the new modular layout:

- Base React + `react-router-dom` + `plotly.js-basic-dist-min` frontend tooling (`frontend/package.json`) and dark/light `ThemeContext`.
- Base Flask blueprint structure (`backend/routes/stock_routes.py`), `backend/core/rate_limit.py`, `backend/core/logging_config.py`, `backend/workers/job_queue.py`, and ReportLab 14-section PDF generator (`backend/services/report_service.py`).
- Bundled historical price snapshots for 15 Indian equities (`frontend/public/snapshots/*.json`) and 4 starter markdown documents (`INFY`, `RELIANCE`, `TCS`, `MARKET`).

---

## 2. Original Engineering Contributions by Hariom

### A. Architecture & Free-Tier Resource Engineering
- Reorganized the monolithic `backend/` and root React files into clean domain packages: `data/`, `ml/`, `models/`, `analytics/`, `research_assistant/`, `backend/`, `frontend/`, `scripts/`, `tests/`, `docs/`.
- Split dependencies into `requirements-runtime.txt`, `requirements-train.txt`, and `requirements-dev.txt`, removing `anthropic`, `redis`, `openpyxl`, `plotly` (server-side), `textblob`, and unused `tf.keras` (2.2 MB) from production runtime.
- Replaced `ExcelStore` (`openpyxl` full-workbook rewrites) with lightweight SQLite (`data/marketlens.db` + `backend/repositories/sqlite_store.py`) and replaced Redis with a bounded thread-safe TTL/LRU cache (`backend/utils/cache.py`).

### B. Financial Data Engineering Pipeline (`data/`, `scripts/ingest_data.py`)
- Built `data/pipeline.py` and `data/repository.py` with strict OHLCV schema validation, chronological sorting before deduplication, strictly causal missing-value imputation, OHLC envelope enforcement, and per-symbol freshness metadata tracking (`data_freshness` table).
- Expanded market coverage to **21 instruments** across Indian equities (NSE/BSE), Indian benchmark indices (`NIFTY50`, `SENSEX`), and international datasets (`SP500`, `AAPL`, `MSFT`).

### C. Offline ML Training, Evaluation & Explainability (`ml/`, `models/`)
- Implemented 23 strictly causal features in `ml/features.py` (lagged returns, SMA/EMA ratios, RSI-14, MACD, Bollinger %B/Width, ATR, realized volatility, volume z-score & ratio) with automated zero-leakage verification tests.
- Built `ml/baselines.py` (Majority Class, Momentum Persistence, Random Walk Zero-Return) and `ml/trainer.py` enforcing chronological Train (70%) / Validation (15%) / Test (15%) splits with `gap = horizon`, 5-fold expanding walk-forward CV, ROC-AUC, F1, Precision/Recall, confusion matrices, volatility forecasting, and 90% residual prediction intervals.
- Separated offline training from runtime inference (`ml/inference.py`) using compact lazy-loaded `.joblib` artifacts (~65–240 KB each) with an LRU cache.
- Created `ml/explainability.py` for global feature & permutation importance, local per-prediction feature attributions, optional offline SHAP precomputation, and low/high volatility regime error analysis.

### D. Zero-Paid-API Research Assistant & Sentiment (`research_assistant/`, `analytics/`)
- Built `research_assistant/corpus.py`, `retriever.py`, and `qa_engine.py` using hybrid SQLite FTS5 + TF-IDF cosine ranking, sentence-level extractive QA with exact `[id]` citations, explicit insufficient-evidence handling, retrieval benchmark evaluation (`Hit@3`, `MRR`), and optional local Ollama support (`research_assistant/optional_llm.py`).
- Fixed the upstream substring-matching bug in sentiment analysis by creating `analytics/sentiment.py` with regex word boundaries, negation/intensifier handling, calibrated confidence, offline curated headline archives, self-evaluation benchmark, and an isolated optional `analytics/finbert_offline.py` module.

### E. Original Frontend Redesign & Unified API (`frontend/`, `backend/routes/`)
- Redesigned the UI under the **MarketLens AI** identity across 9 dedicated workspaces: Overview Dashboard, Historical Market Explorer, Experimental Forecasting, Model Comparison, Explainable AI, Sentiment Lab, Research Assistant, Data & Methodology, and About & Limitations.
- Added standardized REST endpoints (`/health`, `/api/stocks`, `/api/history`, `/api/forecast`, `/api/model-info`, `/api/model-comparison`, `/api/explainability`, `/api/sentiment`, `/api/research`, `/api/data-status`).

### F. Single-Container Docker, GHCR CI/CD & Render Deployment
- Built a 3-stage `Dockerfile` serving React + Flask from the same origin as non-root `appuser` under a 512 MB RAM budget.
- Replaced AWS docs and Docker Hub references with `.github/workflows/ci.yml` (lint, unit/API/leakage tests, frontend build, 512 MB Docker smoke test, GHCR publishing, optional `RENDER_DEPLOY_HOOK`), `.github/workflows/pages.yml`, `scripts/export_static_demo.py`, and `DEPLOYMENT.md`.
