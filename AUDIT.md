# Repository Audit — MarketLens AI

**Audit Date:** 2026-12-09  
**Audited Repository:** `stock-main` (upstream: `SrigadaAkshayKumar/stock`, MIT License)  
**Target Transformation:** **MarketLens AI — Explainable Financial Forecasting and AI-Powered Market Intelligence Platform** (Developed & extended by Hariom)

---

## 1. Existing Architecture Summary

The baseline repository is a full-stack stock analysis web application ("AI Stock Analyzer") structured across two main directories:

| Layer | Existing Implementation | Observations |
|---|---|---|
| **Frontend (`src/`, `public/`)** | React 19 (`react-scripts` 5.0.1), `react-router-dom` v7, `plotly.js` + `react-plotly.js`, `firebase` v11, `framer-motion`, `react-icons` | Uses precomputed JSON snapshots in `public/snapshots/` (16 symbols) and static PDFs in `public/reports/` (15 symbols). Branded as "Stock Analyzer" with upstream links. |
| **Backend (`backend/`)** | Flask 3.1.1 (`app.py`), blueprints `stock_routes` (`/api/stock/<symbol>`, `/api/stock/<symbol>/predict`) and `analysis_routes` (`/api/health`, `/api/stocks`, `/api/stock/<symbol>/*`, `/api/jobs/<id>`). | Two separate API styles coexist (legacy v1 endpoints returning server-built Plotly JSON + v2 JSON endpoints). No root `/health` route; `/` returns plain text. |
| **Storage (`backend/repositories/`)** | `ExcelStore` (`openpyxl`) writing to `storage/dev_database.xlsx`; `db/schema.sql` referenced in comments but missing from repository. | Rewrites the entire `.xlsx` workbook on every insert/update, unsuitable for multi-request production or ephemeral Render containers. |
| **Data (`backend/services/data/`)** | Only 3 CSV files (`INFY.csv`, `RELIANCE.csv`, `TCS.csv`), despite `backend/data/stocks.json` listing 16 Indian equities. | No index datasets (`NIFTY 50`, `SENSEX`), no international equities/benchmarks, no SQLite store, no schema validation or freshness metadata table. |
| **ML Pipeline (`backend/services/`)** | `stock_predict.py` (10-year `LinearRegression` on date ordinals) and `prediction_service.py` (on-request training of `LogisticRegression`, `RandomForestClassifier`, `Ridge`, `GradientBoostingRegressor` using `TimeSeriesSplit`). | Models are trained inside live API requests (`n_jobs=-1`), consuming excess RAM/CPU. No separate chronological test holdout, no serialized artifacts, no ROC-AUC or confusion matrix, no HistGradientBoosting, and no explainability (SHAP / feature / local explanations). Unused `backend/tf.keras` (2.2 MB) and `backend/stock-prediction.ipynb` remain in `backend/`. |
| **RAG & Agent (`backend/services/rag/`, `agent/`)** | `HashingEmbedder` (`2**18` features) + `InMemoryVectorStore` + `AgentService` (intent keyword routing + 9 tools + optional `anthropic` `claude-opus-5-5` LLM synthesis with rule-based fallback). | Only 4 markdown documents exist (`TCS`, `INFY`, `RELIANCE`, `MARKET`). `AgentChat.jsx` hides the mode badge (`null`) when falling back to rule-based mode instead of transparently labeling extractive/rule-based answers. |
| **Sentiment (`backend/services/sentiment_service.py`)** | `TextBlob` polarity + keyword list + optional `NewsAPI` fetch. | Substring check (`word in text`) causes false positives (e.g., `"up"` matches `"update"`). Returns empty data offline when `NEWS_API_KEY` is absent; no offline benchmark dataset or evaluation. |
| **Containers & CI/CD** | Separate `backend/Dockerfile` and `Dockerfile.frontend`, `docker-compose.yml` (API + Nginx + Redis + optional Postgres), `.github/workflows/ci.yml` (pytest + frontend build + `docker build`). | Not unified into a single <=512 MB RAM multi-stage container. `requirements.txt` mixes runtime, optional commercial LLM (`anthropic`), `redis`, `plotly`, `openpyxl`, and invalid `dotenv` package name. No GHCR publishing, no container smoke test, no memory verification. |

---

## 2. Baseline Execution Results

Running `python -m pytest -q tests` in `backend/` against the host Python 3.12.4 environment (before creating an isolated project virtualenv):
- **14 passed, 5 failed** (`ModuleNotFoundError: No module named 'flask_cors'`, `No module named 'textblob'`).
- Confirms missing isolated environment setup and tight coupling of unit tests to optional runtime packages.

---

## 3. Detected Bugs, Leakage Risks & Free-Tier Blockers

1. **Invalid / Heavy Dependencies (`backend/requirements.txt`)**:
   - Lists `dotenv` instead of `python-dotenv`.
   - Includes `anthropic==1.11.0`, `redis==6.4.0`, `plotly==6.2.0`, `openpyxl==3.1.5`, `textblob` inside core runtime requirements.
   - Unused `backend/tf.keras` (2.2 MB) and `backend/airflow_dags/` create bloat and imply TensorFlow/Airflow dependencies not viable in a 512 MB free container.
2. **Runtime ML Training Bottleneck & Missing Holdout Evaluation**:
   - `PredictionService._train()` fits `RandomForestClassifier(n_jobs=-1)` and `GradientBoostingRegressor` inside HTTP request handling and caches full DataFrames + models in an unbounded `_model_cache` dictionary.
   - Model selection uses only 5-fold CV without reporting an independent out-of-sample chronological holdout test set, ROC-AUC, confusion matrix, or calibration/uncertainty intervals.
   - Legacy `stock_predict.py` extrapolates `LinearRegression` on ordinal dates 10 years forward without validation or uncertainty bounds.
3. **Sentiment Substring Matching Bug**:
   - `_analyze_financial_context` and `_count_keyword_matches` check `word in text` instead of whole-word regex boundaries (`\b...\b`), causing false matches (`"up"` in `"update"`, `"win"` in `"window"`).
4. **Offline Data Gap**:
   - `backend/services/data/` only has 3 CSVs (`TCS`, `INFY`, `RELIANCE`), whereas `stocks.json` defines 16 equities. Missing bundled historical data for remaining NSE/BSE stocks, `NIFTY 50`, `SENSEX`, and international benchmarks.
5. **Ephemeral Filesystem Persistence (`ExcelStore`)**:
   - Writing to `dev_database.xlsx` on every request is incompatible with Render's ephemeral disk and slows down API responses.
6. **Paid / External API Coupling**:
   - `.env.example` and `llm_client.py` reference `ANTHROPIC_API_KEY` (`claude-opus-5-5`), `NEWS_API_KEY`, and `firebase.js` uses dummy Firebase credentials (`demo-api-key`) that emit console warnings.
   - `docs/DEPLOYMENT_AWS.md` assumes paid AWS services (ECS Fargate, RDS, ElastiCache, S3, SQS).
7. **Containerization & Deployment Gaps**:
   - Two-container architecture (`backend/Dockerfile` + `Dockerfile.frontend`) cannot deploy as a single free Render Web Service.
   - `.github/workflows/ci.yml` does not publish to `ghcr.io`, run linting, run data-leakage checks, or run a 512 MB RAM container smoke test.
8. **Frontend Limitations**:
   - No dedicated pages/views for Model Comparison, Explainable AI, Financial Sentiment Lab, Research Assistant standalone workspace, Dataset & Methodology, or Limitations.
   - Charting bundles `plotly.js` (~3.5+ MB) alongside `plotly.js-basic-dist-min`, inflating bundle size and memory.

---

## 4. Prioritized Implementation Plan

1. **Priority 1 — Clean Modular Architecture & Dependencies**:
   - Separate `requirements-runtime.txt`, `requirements-train.txt`, `requirements-dev.txt`.
   - Reorganize into clean modular packages (`backend/`, `ml/`, `analytics/`, `research_assistant/`, `data/`, `models/`, `scripts/`, `tests/`, `docs/`), keeping `backend/app.py` cleanly wired and preserving working legacy/v2 compatibility where helpful.
   - Replace `ExcelStore` with lightweight SQLite (`data/marketlens.db` or in-memory/tmp fallback for ephemeral writes) + read-only bundled market dataset & artifacts.
2. **Priority 2 — Financial Data Pipeline (`data/`, `backend/services/`)**:
   - Build historical OHLCV ingestion, schema validation, deduplication, missing-value handling, time-series alignment, and freshness tracking.
   - Bundle validated offline historical datasets (SQLite + compressed JSON/CSV) covering NSE/BSE stocks (including extracted/verified series for the 16 Indian equities), `NIFTY 50`, `SENSEX`, and international benchmarks (`S&P 500`, `NASDAQ`, `AAPL`, `MSFT`, `NVDA` — sourced cleanly or bundled from reproducible market datasets).
3. **Priority 3 — Offline ML Training, Evaluation & Explainability (`ml/`, `analytics/`, `models/`)**:
   - Implement leakage-free feature engineering (lagged returns, SMA/EMA, RSI, MACD, Bollinger Bands, ATR, historical volatility, volume z-score, momentum) strictly causal at time `t`.
   - Implement chronological Train / Validation / Test split + expanding walk-forward CV with `gap=horizon`.
   - Evaluate Logistic Regression, Linear/Ridge Regression, Random Forest, HistGradientBoosting, plus Naive Baselines (Persistence & Majority Class); optional XGBoost/LightGBM support in training script.
   - Compute MAE, RMSE, F1, Precision, Recall, ROC-AUC, Directional Accuracy, Confusion Matrix, and Baseline-relative skill.
   - Precompute global feature importance, permutation importance, local prediction explanations (linear contributions / tree path or SHAP where available in training), uncertainty intervals, and error analysis; serialize compact `.joblib` / `.json` artifacts into `models/` for fast, low-RAM (<400 MB) production inference.
4. **Priority 4 — Research Assistant & Sentiment (`research_assistant/`, `analytics/`)**:
   - Expand curated knowledge base (`data/documents/`) with company profiles, financial terminology, technical indicator guides, model evaluation & forecasting limitation docs.
   - Implement SQLite FTS5 / TF-IDF retrieval + cosine similarity ranking + extractive QA synthesis with exact passage citations and explicit insufficient-evidence handling. Label mode transparently (`extractive_qa`, optional `ollama` for local runs).
   - Fix sentiment word-boundary matching, add lightweight financial lexicon + calibrated scoring + offline evaluation benchmark + optional FinBERT offline module (`ml/finbert_eval.py`) clearly separated from runtime.
5. **Priority 5 — Original MarketLens AI Frontend (`src/` / `frontend/`)**:
   - Complete visual redesign under **MarketLens AI** identity (dark & light themes, responsive desktop/tablet/mobile, accessible navigation, error/loading/empty states).
   - Implement all 9 required views: Overview Dashboard, Historical Market Explorer, Experimental Forecasting, Model Comparison, Explainable AI, Financial Sentiment Analysis, Financial Research Assistant, Dataset & Methodology, About & Limitations.
   - Use lightweight charting (`recharts` or lightweight SVG/Canvas + `plotly.js-basic-dist-min` trimmed to reduce bundle size) and connect to all backend `/api/*` endpoints with static snapshot fallback for GitHub Pages.
6. **Priority 6 — Single-Container Docker, CI/CD (GHCR), Render & Static Demo**:
   - Multi-stage `Dockerfile` (Node build -> Python slim runtime -> non-root user, `$PORT`, `/health`, single-origin React + Flask).
   - `.github/workflows/ci.yml` with lint, unit/API/leakage tests, frontend build, Docker build, 512 MB container smoke test, and GHCR publish (`ghcr.io/<owner>/marketlens-ai:latest` + SHA tags + optional `RENDER_DEPLOY_HOOK`).
   - `.github/workflows/pages.yml` (optional static GitHub Pages demo clearly labeled as precomputed snapshots).
7. **Priority 7 — Verification & Documentation**:
   - Comprehensive pytest + frontend build + Docker 512 MB memory measurement.
   - Author `README.md`, `ARCHITECTURE.md`, `DEPLOYMENT.md`, `CONTRIBUTIONS.md`, `MODEL_CARD.md`, `TEST_REPORT.md`, `INTERVIEW_PREPARATION.md` preserving upstream MIT license & attribution.
