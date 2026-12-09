<div align="center">

# MarketLens AI

### Explainable Financial Forecasting & AI-Powered Market Intelligence Platform

An educational, end-to-end financial analytics, leakage-free machine learning, explainable AI, and document-grounded research assistant platform engineered for Indian and international markets under a 512 MB RAM zero-cost cloud budget.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=0B1220)](https://marketlens-ai-pewu.onrender.com/)
[![CI/CD — MarketLens AI](https://github.com/Hariom9951/MarketLens-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Hariom9951/MarketLens-AI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=0B1220)
![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Multi--Stage-2496ED?logo=docker&logoColor=white)
![GHCR](https://img.shields.io/badge/GHCR-ghcr.io%2Fhariom9951%2Fmarketlens--ai-181717?logo=github&logoColor=white)

**Live Application:** [https://marketlens-ai-pewu.onrender.com/](https://marketlens-ai-pewu.onrender.com/)  
*(Hosted on Render Free Tier — initial requests after idle periods may experience a 20–50 second cold start.)*

</div>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Project Highlights](#project-highlights)
- [Core Features](#core-features)
- [Engineering & Technical Highlights](#engineering--technical-highlights)
- [System Architecture](#system-architecture)
- [Machine Learning Results](#machine-learning-results)
- [Technology Stack](#technology-stack)
- [REST API Reference](#rest-api-reference)
- [Repository Structure](#repository-structure)
- [Installation & Usage](#installation--usage)
- [Deployment](#deployment)
- [Developer & Maintainer](#developer--maintainer)
- [License & Acknowledgements](#license--acknowledgements)

---

## Project Overview

Short-horizon financial forecasting is a classic high-noise, non-stationary time-series problem. Naive ML stock projects routinely suffer from look-ahead data leakage (such as random train/test shuffling or scaling across future observations), uncalibrated confidence scores, heavy runtime memory footprints, and mandatory paid LLM or market-data subscriptions.

**MarketLens AI** addresses these engineering challenges as an **educational and research-oriented market intelligence platform**—never as a guaranteed stock-price predictor or personalized financial advisor. The platform brings together:

- **Financial Data Engineering:** Schema-validated, chronologically aligned OHLCV ingestion with strictly causal imputation and freshness auditing stored in bundled SQLite (`data/marketlens.db`).
- **Leakage-Free Machine Learning:** Offline training across 23 strictly causal technical features, chronological Train/Validation/Test splits with horizon gaps, 5-fold walk-forward cross-validation, and honest benchmarking against naive baselines.
- **Explainable AI (XAI):** Global permutation importance, native model weights, local per-prediction feature attributions, volatility-regime error breakdowns, and validation-calibrated uncertainty intervals.
- **Document-Grounded Research Assistant:** Zero-paid-API extractive question answering powered by hybrid SQLite FTS5 (BM25) + TF-IDF cosine retrieval, inline passage citations, and explicit insufficient-evidence refusal.
- **Resource-Efficient Cloud Deployment:** A single multi-stage Docker container serving both the compiled React 19 UI and Flask/Gunicorn API within a 512 MB RAM free-tier hosting envelope via GitHub Actions, GHCR, and Render.

---

## Project Highlights

| Metric | Verified Value | Details |
|---|---|---|
| **Covered Instruments** | **21** | 16 NSE/BSE equities, 2 Indian indices (`NIFTY50`, `SENSEX`), 3 international instruments (`SP500`, `AAPL`, `MSFT`) |
| **Trained ML Artifacts** | **42** | Pre-trained `.joblib` bundles (21 instruments × 1-day & 5-day horizons) |
| **Causal Technical Features** | **23** | Strictly backward-looking return, trend, momentum, volatility, and volume features |
| **Interactive Frontend Pages** | **9** | Purpose-built React 19 analytics workspaces with light & dark themes |
| **Automated Tests Passing** | **20** | 19 Pytest tests (unit, API, leakage, research QA, memory) + 1 Jest component test |
| **ML Artifact Storage** | **6.60 MiB** | `6,917,284` bytes total across all 42 `.joblib` artifacts (`67–243 KB` each) |
| **Measured Server RSS** | **179.76 MB** | Windows process `WorkingSetSize` after loading FTS5/TF-IDF, sentiment, and 7 symbol artifacts |
| **Container Memory Limit** | **512 MB** | Enforced in CI Docker smoke tests (`--memory=512m --memory-swap=512m`) |
| **Mandatory Paid APIs** | **0** | Operates fully offline/free without OpenAI, Anthropic, Redis, or paid DB subscriptions |

---

## Core Features

- **Financial Data Engineering (`data/pipeline.py`, `data/repository.py`):** Validates required OHLCV schemas (`Date`, `Open`, `High`, `Low`, `Close`, `Volume`), sorts chronologically before deduplication (`keep="last"`), performs causal missing-value imputation (same-day `Close`, never future backfill), enforces OHLC envelope invariants, and logs per-symbol quality audits into SQLite `data_freshness`.
- **Experimental Machine Learning Forecasting (`ml/trainer.py`, `ml/inference.py`):** Evaluates `LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `LinearRegression`, and `Ridge` (with optional offline `XGBoost`/`LightGBM` support via `--include-optional`) for 1-day and 5-day horizons, predicting direction probability, expected return/price, and forward annualized volatility.
- **Walk-Forward Cross-Validation (`ml/trainer.py`):** Uses 5-fold expanding `TimeSeriesSplit(gap=horizon)` inside the Train+Validation partition for candidate model selection before evaluating once on the held-out Test partition.
- **Data Leakage Prevention (`ml/features.py`, `tests/test_ml_and_leakage.py`):** Enforces strictly causal rolling/lagged computations, pipeline-scoped `StandardScaler` fitting, and `gap = horizon` buffers between Train (70%), Validation (15%), and Test (15%) splits—verified by automated invariance tests that perturb future rows and assert zero change in past features.
- **Explainable AI (`ml/explainability.py`):** Computes out-of-sample permutation importance and native weights on the Validation split, optional offline SHAP summaries (`--include-optional` / `shap`), runtime local per-prediction feature attributions, low- vs. high-volatility regime error analysis, and largest historical test misses.
- **Uncertainty Estimation (`ml/trainer.py`, `ml/inference.py`):** Constructs 90% prediction intervals (`±1.645 * val_residual_std`) calibrated strictly on the Validation split to avoid test-set leakage, and reports empirical test-set coverage alongside each model's evaluation summary.
- **Financial Sentiment Analysis (`analytics/sentiment.py`, `analytics/finbert_offline.py`):** Scores curated offline and optional live headlines using regex word-boundary lexicon matching (fixing substring false positives), two-token negation/intensifier windows, `tanh` confidence calibration, historical sentiment timelines, interactive text scoring (`POST /api/sentiment`), and an isolated offline FinBERT module excluded from the 512 MB runtime.
- **Document-Grounded Research Assistant (`research_assistant/`):** Default public mode is **extractive QA (`answer_mode: "extractive_qa"`)**—not an LLM-generated chatbot. It indexes curated Markdown knowledge documents in `data/documents/` using hybrid SQLite FTS5 (BM25) + TF-IDF cosine similarity, extracts top-matching sentences alongside SQLite quantitative metrics, attaches `[1]`/`[2]` citations, and triggers an explicit insufficient-evidence response when retrieval scores fall below threshold. Local users can optionally enable Ollama (`OLLAMA_ENABLED=false` by default).
- **Interactive React Dashboard (`frontend/src/pages/`):** Nine responsive workspaces (Overview, Market Explorer, Forecasting, Model Comparison, Explainable AI, Sentiment Lab, Research Assistant, Data & Methodology, About & Limitations) with loading, empty, and error states, light/dark themes, and static snapshot fallback.
- **Automated CI/CD (`.github/workflows/ci.yml`):** Executes `ruff` linting, `pytest`, React Jest tests and production build, a `linux/amd64` Docker build and 512 MB smoke test across live endpoints, and automated GHCR publishing on `main` using `GITHUB_TOKEN`.
- **Free Cloud Deployment (`Dockerfile`, `DEPLOYMENT.md`):** Single non-root container serving the React SPA and Flask/Gunicorn API from the same origin on `0.0.0.0:$PORT` with `/health` monitoring on Render's free tier.

---

## Engineering & Technical Highlights

MarketLens AI combines modular financial data engineering, explainable machine learning, intelligent document retrieval, interactive analytics and automated cloud deployment into a unified financial research platform maintained and extended by Hariom Yadav.

| Area | Original Contributions in MarketLens AI |
|---|---|
| **Data Pipeline** | Built modular `data/pipeline.py` & `data/repository.py`; replaced Excel workbook (`openpyxl`) storage with indexed SQLite (`data/marketlens.db`); expanded coverage to 21 instruments including `NIFTY50`, `SENSEX`, `SP500`, `AAPL`, and `MSFT`. |
| **ML & Leakage Safety** | Designed 23 causal features (`ml/features.py`), deterministic naive baselines (`ml/baselines.py`), chronological 70/15/15 splits with `gap = horizon`, offline training vs. lazy LRU-cached runtime inference, and automated zero-leakage tests. |
| **Explainability & Uncertainty** | Created `ml/explainability.py` (permutation importance, local feature attributions, volatility-regime error breakdown) and moved 90% residual interval calibration strictly to the Validation split with empirical test coverage tracking. |
| **Research QA & Sentiment** | Replaced paid Anthropic LLM coupling with hybrid SQLite FTS5 BM25 + TF-IDF extractive QA (`research_assistant/`) featuring citations and insufficient-evidence refusal; fixed sentiment substring bugs with word-boundary & negation handling (`analytics/sentiment.py`). |
| **Frontend Redesign** | Redesigned the UI into 9 dedicated MarketLens AI workspaces connected to standardized `/api/*` endpoints, removed dummy Firebase auth code and full `plotly.js` bundle bloat, and added `static_demo.json` fallback. |
| **DevOps & Free Hosting** | Consolidated separate containers into one 3-stage `Dockerfile` (`<=512 MB` RAM), split runtime/train/dev requirements, automated CI/CD publishing to `ghcr.io/hariom9951/marketlens-ai:latest`, and deployed live on Render Free Tier. |

---

## System Architecture

### 1. Complete Application Architecture

```mermaid
flowchart LR
    U["User Browser"] -->|"HTTPS (Same-Origin)"| SPA["React 19 SPA (frontend/build)"]
    SPA -->|"REST API (/api/*, /health)"| API["Flask + Gunicorn (1 Worker, 4 Threads)"]
    API --> CACHE["Bounded LRU/TTL Cache (Max 256)"]
    API --> DB["SQLite Repository (data/marketlens.db)"]
    API --> ML["Lazy InferenceEngine (models/artifacts/*.joblib)"]
    API --> QA["ResearchAssistant (FTS5 + TF-IDF Extractive QA)"]
    API --> SENT["FinancialSentimentAnalyzer (Lexicon + Negation)"]
```

### 2. Financial Data Engineering Pipeline

```mermaid
flowchart TD
    S1["Bundled Snapshots & CSVs"] --> P["data/pipeline.py: validate_and_clean_ohlcv"]
    S2["Optional Yahoo Chart API"] --> P
    P --> V["Schema Validation (Date, O, H, L, C, V)"]
    V --> D["Chronological Sort & Dedup (keep=last)"]
    D --> M["Causal Imputation (No Future Backfill)"]
    M --> E["OHLC Envelope Enforcement"]
    E --> DB["SQLite: ohlcv_prices + data_freshness"]
```

### 3. Machine Learning Training & Inference Pipeline

```mermaid
flowchart LR
    DB["SQLite OHLCV"] --> FE["ml/features.py (23 Causal Features)"]
    FE --> SP["Chronological Split: 70% Train / 15% Val / 15% Test (gap=horizon)"]
    SP --> CV["5-Fold Walk-Forward TimeSeriesSplit (Train+Val)"]
    CV --> SEL["Select Classifier & Regressor vs Naive Baselines"]
    SEL --> CAL["Calibrate 90% Interval Std on Validation Split"]
    CAL --> EVAL["Out-of-Sample Test Metrics & Empirical Coverage"]
    CAL --> XAI["ml/explainability.py (Permutation Imp & Error Regimes)"]
    EVAL --> ART["Compact .joblib Artifacts (6.60 MiB) -> Lazy Runtime Inference"]
```

### 4. Research Assistant Retrieval Pipeline

```mermaid
sequenceDiagram
    participant User
    participant API as POST /api/research
    participant Ret as HybridRetriever (SQLite FTS5 + TF-IDF)
    participant QA as ResearchAssistant
    User->>API: question + optional symbol
    API->>Ret: retrieve(question, symbol)
    Ret-->>QA: Ranked Document Passages + BM25/Cosine Scores
    QA->>QA: Extract Matching Sentences + Quantitative SQLite/ML Context
    alt No relevant passage & no quantitative context
        QA-->>User: insufficient_evidence=true (explicit refusal)
    else Grounded evidence available
        QA-->>User: answer_mode="extractive_qa" + [1]..[K] citations
    end
```

### 5. CI/CD & Cloud Deployment Pipeline

```mermaid
flowchart LR
    GH["GitHub Repository (Hariom9951/MarketLens-AI)"] --> CI["GitHub Actions (.github/workflows/ci.yml)"]
    CI --> LINT["Ruff Lint + Pytest (19 Tests) + Jest & React Build"]
    LINT --> SMK["Docker Build (linux/amd64) + 512 MB Smoke Test"]
    SMK -->|"main branch only"| GHCR["GHCR (ghcr.io/hariom9951/marketlens-ai:latest)"]
    GHCR --> RND["Render Free Web Service (https://marketlens-ai-pewu.onrender.com/)"]
```

---

## Machine Learning Results

All 42 models (21 instruments × 1-day and 5-day trading horizons) are evaluated offline in [ml/trainer.py](ml/trainer.py) on strictly chronological held-out Test splits (`15%` of history, separated from Validation by `gap = horizon`). Full per-symbol results and confusion matrices are stored in [models/evaluation_report.json](models/evaluation_report.json) and summarized in [MODEL_CARD.md](MODEL_CARD.md).

### Aggregate Out-of-Sample Test Metrics (42 Models)

| Evaluation Metric | Measured Result | Baseline / Target | Interpretation |
|---|---:|---:|---|
| **Mean Directional Accuracy** | **50.87%** | **51.59%** (Majority-Class Baseline) | Models do **not** beat the majority baseline on average |
| **Mean Price MAE Skill vs. Random Walk** | **-1.12%** | **0.00%** (Zero-Return Persistence) | Regression error is slightly worse than naive no-change persistence on average |
| **Empirical Uncertainty Interval Coverage** | **83.07%** | **90.00%** (Nominal Target, `±1.645σ` Val-Calibrated) | Lower than 90% due to fat-tailed equity returns and volatility clustering |

> **Scientific Interpretation:** On average across the 21 instruments, public daily OHLCV technical indicators do **not** outperform naive majority-class or random-walk baselines. Individual assets vary (e.g., `BAJFINANCE` 1d achieves `60.45%` vs. `51.98%` baseline, whereas `HINDUNILVR` 5d scores `35.84%` vs. `57.80%`), reflecting low signal-to-noise ratio in daily price series and regime shifts—reinforcing why MarketLens AI displays baseline comparisons and empirical interval coverage alongside every forecast.

---

## Technology Stack

| Layer | Technologies Implemented |
|---|---|
| **Frontend** | React 19, JavaScript, React Router, Plotly (`plotly.js-basic-dist-min`), CSS Modules |
| **Backend** | Python 3.11/3.12, Flask 3.1, Flask-CORS, Gunicorn |
| **Machine Learning** | Scikit-learn (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `LinearRegression`, `Ridge`), NumPy, Pandas, SciPy, Joblib *(optional offline `XGBoost` & `LightGBM`)* |
| **Explainable AI** | Scikit-learn Permutation Importance, Exact Linear/Perturbation Local Attributions, Regime Error Analysis *(optional offline `SHAP`)* |
| **NLP & Retrieval** | SQLite FTS5 (BM25), Scikit-learn `TfidfVectorizer` + Cosine Similarity, Extractive QA, Lexicon Sentiment *(optional local Ollama & offline FinBERT)* |
| **Database** | SQLite (`data/marketlens.db` for market data & freshness; in-memory/ephemeral SQLite for runtime state) |
| **Testing & Linting** | Pytest (19 tests), Jest / React Testing Library (1 test), Ruff |
| **DevOps & Hosting** | Multi-stage Docker (`linux/amd64`), Docker Compose, GitHub Actions, GHCR, Render Free Web Service |

---

## REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | `GET` | Container readiness, offline status, loaded model count, zero-paid-API flag |
| `/api/stocks` | `GET` | Catalog of all 21 supported Indian & international instruments |
| `/api/data-status` | `GET` | SQLite `data_freshness` ingestion & cleaning quality audit |
| `/api/history?symbol=TCS&period=1y` | `GET` | Historical OHLCV series, data source, and ingestion timestamp |
| `/api/forecast?symbol=TCS&horizon=5` | `GET` | 1d/5d forecast, probability, validation-calibrated 90% interval, backtest & local drivers |
| `/api/model-info` | `GET` | Schema version, aggregate test metrics, and documented model limitations |
| `/api/model-comparison?symbol=TCS&horizon=5` | `GET` | All candidate classifiers, regressors, baselines, and confusion matrices |
| `/api/explainability?symbol=TCS&horizon=5` | `GET` | Global permutation importance, local prediction drivers, and volatility-regime errors |
| `/api/sentiment?symbol=TCS` | `GET` / `POST` | Curated headline sentiment timeline (`GET`) or custom text scoring (`POST`) |
| `/api/research` | `POST` | Document-grounded extractive QA with citations (`{"question": "...", "symbol": "TCS"}`) |
| `/api/stock/<symbol>/report.pdf` | `GET` | Downloadable 14-section ReportLab PDF analysis report |

---

## Repository Structure

```text
MarketLens-AI/
├── frontend/                   # React 19 UI (9 workspaces, dark/light themes, static fallback)
├── backend/                    # Flask app, validation, rate limiting, SQLite runtime store, PDF reports
├── data/                       # OHLCV pipeline, catalog.json, marketlens.db (21 instruments), knowledge docs
├── ml/                         # Causal features (23), baselines, offline trainer, lazy inference, XAI
├── models/                     # 42 compact .joblib artifacts (6.60 MiB) + evaluation_report.json
├── analytics/                  # Technical indicators, quantitative risk, lexicon sentiment & offline FinBERT
├── research_assistant/         # Corpus chunker, SQLite FTS5 + TF-IDF retriever, extractive QA, Ollama hook
├── scripts/                    # Offline data ingestion (ingest_data.py) & static demo exporter
├── tests/                      # Automated Pytest suite (unit, API, leakage, research QA, memory/artifacts)
├── .github/workflows/          # ci.yml (lint, tests, 512 MB Docker smoke, GHCR) & pages.yml (static demo)
├── Dockerfile                  # 3-stage single-container production build (non-root, <=512 MB RAM)
├── docker-compose.yml          # Single-command local stack with 512 MB memory limit
├── requirements-runtime.txt    # Lean production dependencies
├── requirements-train.txt      # Offline ML training & optional XGBoost/LightGBM/SHAP/yfinance
├── requirements-dev.txt        # Pytest & Ruff
├── ARCHITECTURE.md             # Detailed architecture diagrams and design rationale
├── AUDIT.md                    # Initial repository audit & remediation record
├── CONTRIBUTIONS.md            # Explicit upstream attribution & Hariom Yadav's contributions
├── DEPLOYMENT.md               # Step-by-step GHCR + Render + GitHub Pages instructions
├── INTERVIEW_PREPARATION.md    # Technical walkthrough and interview Q&A guide
├── MODEL_CARD.md               # Model scope, features, chronological metrics, and limitations
├── TEST_REPORT.md              # Verified test outputs and measured memory footprint
└── LICENSE                     # MIT License (preserving upstream copyright + 2026 extensions)
```

---

## Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/Hariom9951/MarketLens-AI.git
cd MarketLens-AI
```

### 2. Backend Setup & Local Server
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt

# Start Flask API (serves compiled frontend/build if present)
python backend/app.py
```

### 3. Frontend Setup (Development Mode)
```bash
cd frontend
npm ci --legacy-peer-deps
REACT_APP_API_URL=http://localhost:10000 npm start
```

### 4. Offline Data Ingestion & Model Training
```bash
# Optional: refresh SQLite historical OHLCV datasets
python scripts/ingest_data.py

# Re-train all 42 portable scikit-learn artifacts & update models/evaluation_report.json
python ml/trainer.py --horizons 1 5
```

### 5. Automated Tests & Linting
```bash
# Python linting & test suite (19 tests)
ruff check data ml analytics research_assistant backend/app.py backend/core backend/routes backend/repositories backend/services backend/utils scripts tests
pytest -v tests

# Frontend Jest test & production build
cd frontend
CI=true npm test -- --watchAll=false
CI=true GENERATE_SOURCEMAP=false npm run build
```

### 6. Docker Execution & Pulling from GHCR
```bash
# Build & run locally with 512 MB memory cap via Docker Compose
docker compose up --build

# Or pull and run the verified production image from GitHub Container Registry
docker pull ghcr.io/hariom9951/marketlens-ai:latest
docker run --rm -p 10000:10000 -e PORT=10000 --memory=512m ghcr.io/hariom9951/marketlens-ai:latest
```

---

## Deployment

**Deployment Pipeline:**  
`GitHub Repository` → `GitHub Actions` → `Automated Testing` → `Docker Build` → `GHCR` → `Render`

- **Production Container:** `ghcr.io/hariom9951/marketlens-ai:latest`
- **Live Application:** [https://marketlens-ai-pewu.onrender.com/](https://marketlens-ai-pewu.onrender.com/)

### Free-Tier Hosting Characteristics & Constraints
- **Cold Starts:** Render's free Web Service spins down after 15 minutes of inactivity; the first request after idle may take 20–50 seconds before `/health` responds.
- **Memory & CPU Budget:** Runs inside a 512 MB RAM / 0.1 shared vCPU container using 1 Gunicorn worker (`--threads 4`, `OPENBLAS_NUM_THREADS=1`), lazy LRU-cached `.joblib` artifacts, and bounded caches.
- **Ephemeral Storage:** Bundled `data/marketlens.db` and `models/artifacts/` are baked read-only into the container image so restarts preserve full functionality without external databases or Redis.
- **Redeployment:** Image-backed Render services can be redeployed manually from the Render dashboard or automatically via an optional `RENDER_DEPLOY_HOOK` GitHub secret after GHCR publication. See [DEPLOYMENT.md](DEPLOYMENT.md) for the complete deployment walkthrough and optional GitHub Pages fallback setup.

---

## Developer & Maintainer

**Hariom Yadav**  
AI/ML Engineering | Software Development | Financial Analytics  
GitHub: [https://github.com/Hariom9951](https://github.com/Hariom9951)

**Verified Engineering & Maintenance Scope:** Designed and implemented the modular `data/`, `ml/`, `analytics/`, and `research_assistant/` pipelines; engineered leakage-free chronological evaluation, validation-calibrated uncertainty intervals, and explainability diagnostics; redesigned the 9-page React UI; optimized the single-container Docker image for 512 MB RAM; and maintains the GitHub Actions CI/CD, GHCR container releases, and Render deployment.

---

## License & Acknowledgements

MarketLens AI is distributed under the MIT License.

Copyright © 2026 Hariom Yadav — Original contributions and extensions.

MarketLens AI incorporates and extends MIT-licensed open-source foundations from [`SrigadaAkshayKumar/stock`](https://github.com/SrigadaAkshayKumar/stock) (Copyright © 2025 Srigada Akshay Kumar). All original copyright notices and a clear breakdown distinguishing inherited components from original engineering contributions are preserved in [LICENSE](LICENSE) and [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

See [LICENSE](LICENSE) for complete licensing terms.
