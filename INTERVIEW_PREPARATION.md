# Interview Preparation & Engineering Defense Guide — MarketLens AI

This guide explains every architectural, ML, GenAI, data engineering, and DevOps decision in **MarketLens AI** in clear, beginner-friendly language so you can explain and defend the project confidently in technical interviews.

---

## 1. Elevator Pitch (30 Seconds)
> "MarketLens AI is an explainable financial forecasting and market intelligence platform I built by extending an open-source stock analyzer. I redesigned it around a strict zero-cost architecture: a SQLite financial data pipeline covering Indian and international markets, an offline ML training pipeline with chronological leakage-free validation, an explainable AI module with permutation importance and regime error analysis, a hybrid SQLite FTS5 + TF-IDF extractive research assistant with zero paid LLM APIs, a redesigned 9-page React dashboard, and a single-container Docker deployment published via GitHub Actions to GHCR for Render's 512 MB free tier."

---

## 2. Project Architecture & Engineering Trade-offs

- **Why keep Flask instead of rewriting everything in FastAPI?**
  - The baseline backend already used Flask blueprints cleanly, and our workload is CPU-bound/synchronous scikit-learn + SQLite reads rather than high-concurrency async I/O. Retaining Flask avoided unnecessary churn while allowing us to add strict input validation, bounded caching, request size limits, and unified SPA serving.
- **Why single-container deployment (React static bundle inside Flask) instead of Nginx + Flask + Redis?**
  - Render's free tier provides a single 512 MB RAM Web Service per deployment. Running separate Nginx and Redis containers isn't supported inside one free Web Service, so a 3-stage `Dockerfile` builds React in Node, installs lean Python runtime packages, and serves both `/` (React SPA) and `/api/*` (Flask/Gunicorn) from the same origin.

---

## 3. Data Engineering (`data/pipeline.py`, `data/repository.py`)

- **How do you prevent bad data or look-ahead leakage during cleaning?**
  - Every OHLCV dataset passes through `validate_and_clean_ohlcv()`:
    1. Verifies required columns (`Date`, `Open`, `High`, `Low`, `Close`, `Volume`).
    2. Parses dates chronologically and sorts ascending **before** deduplication (`keep="last"`).
    3. Imputes missing `Open`/`High`/`Low` using same-day `Close` (never backward-filling tomorrow's price into yesterday's row).
    4. Enforces OHLC envelope invariants (`High >= max(O, C, L)` and `Low <= min(O, C, H)`).
    5. Logs exact quality counts (`duplicates_removed`, `missing_values_filled`, `date_start`, `date_end`) into SQLite's `data_freshness` table.
- **Why replace `ExcelStore` (`openpyxl`) with SQLite?**
  - Writing to an `.xlsx` workbook loads and rewrites the entire file on every single API insert/update, which is slow, memory-heavy, and breaks on Render's ephemeral disk. SQLite provides indexed reads (`O(log N)`), built-in FTS5 full-text search, and zero external DB cost.

---

## 4. Machine Learning, Validation & Data Leakage (`ml/`)

- **How do you prevent data leakage in time-series forecasting?**
  1. **Causal features only**: Every feature in `ml/features.py` (lagged returns, SMA/EMA, RSI-14, MACD, Bollinger %B, ATR, rolling volatility, volume z-score) uses backward-looking windows only. We even wrote an automated test (`test_zero_future_data_leakage_in_features`) that corrupts future rows `t+1..end` and asserts that features at `<= t` remain identical bit-for-bit.
  2. **Chronological splits with a gap**: Instead of random `train_test_split`, we split chronologically into 70% Train / 15% Validation / 15% Test with a **`gap = horizon`** row buffer between splits so multi-day forward targets never overlap across split boundaries.
  3. **Expanding Walk-Forward CV**: Inside Train+Validation, `TimeSeriesSplit(n_splits=5, gap=horizon)` selects the best candidate model before ever touching the held-out Test set.
- **Why include naive baselines (Majority Class & Random Walk)?**
  - In financial markets, a classifier scoring 52% accuracy looks useless if the stock went up 55% of days (Majority Baseline = 55%). Comparing every model against Majority Class (direction) and Zero-Return Random Walk (price MAE) ensures complete honesty—even when models do not beat the baseline!
- **Why move ML training offline instead of training per API request?**
  - Training `RandomForestClassifier(n_jobs=-1)` inside a live HTTP request burns CPU and RAM. By training offline (`ml/trainer.py`) and saving compact `.joblib` artifacts (~65–240 KB each) loaded lazily via an LRU cache (`max_cached=12`), inference takes milliseconds and uses minimal RAM.

---

## 5. Explainable AI (`ml/explainability.py`)

- **How does Explainable AI work without loading heavy runtime libraries?**
  - **Global Importance**: During offline evaluation on the held-out Test set, we compute both native model weights (`coef_` or `feature_importances_`) and out-of-sample **Permutation Importance** (measuring accuracy/MAE drop when each feature is shuffled), plus optional offline SHAP (`shap.TreeExplainer` / `LinearExplainer` if installed in training env).
  - **Local Prediction Explanations**: At inference time, linear models compute exact `scaled_x * coef` contributions; tree models compute lightweight single-feature perturbation attributions relative to the training median baseline.
  - **Error Analysis**: Splits test residuals into Low-Volatility vs High-Volatility regimes and surfaces the largest historical percentage misses.

---

## 6. Document-Grounded Research Assistant & Sentiment (`research_assistant/`, `analytics/`)

- **How does the Research Assistant work without OpenAI or Anthropic API keys?**
  - It uses a **hybrid retriever** (`research_assistant/retriever.py`): SQLite **FTS5 BM25** lexical search combined with **scikit-learn TF-IDF cosine similarity** (`0.75 * tfidf + 0.25 * fts5`).
  - `qa_engine.py` ranks top passages, extracts the highest-overlap sentences, appends live/bundled quantitative data (price, indicators, ML forecast, risk) when an asset is selected, attaches `[1]`, `[2]` citations, and triggers an **insufficient-evidence guard** when no passage exceeds the relevance threshold.
  - Crucially, every response carries `answer_mode: "extractive_qa"` so extractive answers are never misrepresented as LLM-generated text. Users running locally can optionally enable Ollama via `OLLAMA_ENABLED=true`.
- **What bug did you fix in financial sentiment analysis?**
  - The upstream code checked `if word in text` using substring matching, so `"up"` matched `"update"` and `"win"` matched `"window"`. I rewrote `analytics/sentiment.py` using regex token boundaries, added negation window checks (`"no growth"` flips polarity), calibrated confidence with `tanh`, added curated offline headlines, and built a labeled evaluation benchmark. FinBERT is isolated in `analytics/finbert_offline.py` so PyTorch/Transformers never bloat the 512 MB production container.

---

## 7. Docker, GHCR & Free-Tier Optimization

- **How did you optimize for Render's 512 MB RAM limit?**
  1. Separated `requirements-runtime.txt` (~11 lean packages) from `requirements-train.txt` and `requirements-dev.txt`.
  2. Removed `anthropic`, `redis`, `openpyxl`, `textblob`, server-side `plotly`, `yfinance` from runtime, and deleted the unused 2.2 MB `tf.keras` file.
  3. Used single-worker Gunicorn (`--workers 1 --threads 4 --max-requests 500`) + bounded LRU caches (max 12 ML artifacts, max 25 OHLCV DataFrames, max 256 API responses).
  4. Verified container startup and API responses under `docker run --memory=512m` and measured actual RSS memory.
- **How does CI/CD work with GHCR?**
  - `.github/workflows/ci.yml` runs `ruff` linting, `pytest` (unit + API + leakage tests), React production build, and a 512 MB Docker smoke test. Only when all tests pass on `main`/`master` does `publish-ghcr` push `ghcr.io/<owner>/marketlens-ai:latest` using `secrets.GITHUB_TOKEN` (zero external registry credentials).
