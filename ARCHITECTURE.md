# System Architecture — MarketLens AI

**MarketLens AI — Explainable Financial Forecasting and AI-Powered Market Intelligence Platform**

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    U["User Browser"] -->|"HTTPS / Same-Origin"| F["React 19 SPA (frontend/build)"]
    F -->|"JSON REST APIs (/api/*, /health)"| B["Flask + Gunicorn Server (1 worker, 4 threads)"]
    B --> C["Bounded LRU/TTL Cache (max 256 entries)"]
    B --> D["MarketDataRepository (data/marketlens.db SQLite)"]
    B --> M["Lazy InferenceEngine (models/artifacts/*.joblib)"]
    B --> R["ResearchAssistant (SQLite FTS5 + TF-IDF Extractive QA)"]
    B --> A["FinancialSentimentAnalyzer (Lexicon + Negation)"]

    OFFLINE["Offline Scripts (scripts/ingest_data.py, ml/trainer.py)"] -->|"Validates & Cleans OHLCV"| D
    OFFLINE -->|"Chronological Eval & Export"| M
```

---

## 2. Financial Data Engineering Pipeline

```mermaid
flowchart TD
    S1["Bundled Snapshots & CSVs"] --> P["data/pipeline.py: validate_and_clean_ohlcv"]
    S2["Optional Yahoo Finance v8 Chart API"] --> P
    P --> V["Schema Check (Date, O, H, L, C, V)"]
    V --> D["Chronological Sort & Dedup (keep='last')"]
    D --> M["Causal Imputation (No Future Backfill)"]
    M --> E["OHLC Envelope Enforcement"]
    E --> DB["SQLite: ohlcv_prices + data_freshness"]
```

### Key Data Design Decisions
- **SQLite (`data/marketlens.db`) over Excel (`openpyxl`)**: Eliminates full-workbook rewrites on every API mutation, provides indexed queries (`idx_ohlcv_symbol_date`), and tracks per-symbol ingestion quality (`duplicates_removed`, `missing_values_filled`, `date_start`, `date_end`, `ingested_at`).
- **Offline-First Resilience**: All 21 covered instruments (16 NSE/BSE equities, `NIFTY50`, `SENSEX`, `SP500`, `AAPL`, `MSFT`) are stored locally in SQLite. Optional `LIVE_MARKET_DATA=true` attempts Yahoo Finance v8 fetches and silently falls back to SQLite if external providers rate-limit or fail.

---

## 3. ML Training, Validation & Explainability Pipeline

```mermaid
flowchart LR
    DB["SQLite OHLCV"] --> FE["ml/features.py (23 Causal Features)"]
    FE --> SP["Chronological Split: 70% Train / 15% Val / 15% Test (gap = horizon)"]
    SP --> CV["5-Fold TimeSeriesSplit (gap = horizon) on Train+Val"]
    CV --> SEL["Select Best Classifier & Regressor vs Naive Baselines"]
    SEL --> EVAL["Held-Out Test Evaluation (Acc, F1, ROC-AUC, MAE, RMSE)"]
    EVAL --> XAI["ml/explainability.py (Permutation Imp, Error Regimes, Optional SHAP)"]
    EVAL --> ART["Compact .joblib Artifacts (~65-240 KB) + evaluation_report.json"]
```

### Why Training Is Separated From Runtime Inference
- Fitting Random Forests or Gradient Boosted Trees on every HTTP request spikes CPU and memory above Render's 512 MB limit.
- `ml/trainer.py` executes offline and exports compact `.joblib` artifacts without training DataFrames attached.
- At runtime, `ml/inference.py` loads artifacts lazily into a bounded 12-item `OrderedDict` LRU cache, keeping memory footprint low and response latency under milliseconds.

---

## 4. Document-Grounded Research Assistant (Zero Paid LLMs)

```mermaid
sequenceDiagram
    participant User
    participant API as POST /api/research
    participant Ret as HybridRetriever (FTS5 + TF-IDF)
    participant QA as ResearchAssistant
    User->>API: question + optional symbol
    API->>Ret: retrieve(question, symbol)
    Ret-->>QA: Top-K ranked passages + scores
    QA->>QA: Extract matching sentences + quantitative SQLite/ML facts
    alt No relevant passage & no quantitative context
        QA-->>User: insufficient_evidence=true (explicit refusal to guess)
    else Grounded evidence found
        QA-->>User: answer_mode="extractive_qa" + [1]..[K] citations
    end
```

---

## 5. Free-Tier Container & CI/CD Pipeline

```mermaid
flowchart LR
    GH["GitHub Push / PR"] --> CI["GitHub Actions (.github/workflows/ci.yml)"]
    CI --> LINT["Ruff Lint + Pytest (Unit, API, Leakage)"]
    LINT --> FE["React Production Build"]
    FE --> SMK["Docker Build + 512 MB RAM Smoke Test"]
    SMK -->|"Main Branch Only"| GHCR["Push ghcr.io/<owner>/marketlens-ai:latest"]
    GHCR --> RND["Render Free Web Service (512 MB RAM)"]
```
