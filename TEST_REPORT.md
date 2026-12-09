# Verification & Test Report — MarketLens AI

**Verification Date:** 2026-12-09  
**Environment:** Windows 11 · Python 3.12.4 (`.venv`) · Node v24.18.0 · npm 11.16.0

---

## 1. Automated Python Linting & Unit / Integration / Leakage Tests

### Command Executed
```powershell
.\.venv\Scripts\python.exe -m ruff check data ml analytics research_assistant backend\app.py backend\core backend\routes backend\repositories backend\services backend\utils scripts tests
.\.venv\Scripts\python.exe -m pytest -v tests
```

### Results
- **Ruff Linter:** `All checks passed!` (0 errors).
- **Pytest Suite:** **`19 passed in 40.13s`** (0 failed, 0 skipped):
  - `tests/test_api_integration.py` (3/3 passed): `/health`, `/api/health`, `/api/stocks`, `/api/data-status`, `/api/history`, `/api/forecast`, `/api/model-info`, `/api/model-comparison`, `/api/explainability`, `/api/sentiment` (GET & POST), `/api/research`, `/api/stock/INFY/report.pdf`, plus 400/404 validation error tests.
  - `tests/test_data_pipeline.py` (4/4 passed): OHLCV schema validation rejection, deduplication & chronological sorting, causal missing-value imputation, SQLite repository coverage for 21 instruments (16 equities, 2 Indian indices, 3 international instruments).
  - `tests/test_ml_and_leakage.py` (6/6 passed): Zero-future-data-leakage invariance test (`test_zero_future_data_leakage_in_features`), chronological `gap = horizon` split enforcement, deterministic baseline verification, end-to-end synthetic training with validation-only interval calibration & empirical coverage check, target exclusion from `FEATURE_COLUMNS`, and pretrained `.joblib` inference check.
  - `tests/test_research_and_sentiment.py` (4/4 passed): Word-boundary regex test preventing `"update"`/`"window"` false positives, negation handling & benchmark accuracy check, diverse extractive QA queries with verified citations & retrieval benchmark (`Hit@3 >= 0.75`), Ollama disabled by default, and insufficient-evidence guard.
  - `tests/test_resource_usage.py` (2/2 passed): Multi-symbol inference `tracemalloc` peak check (<150 MB) and artifact size bound check (`42` `.joblib` files totaling `6.59 MB`).

---

## 2. Frontend Build & Component Tests

### Commands Executed
```powershell
cd frontend
$env:CI="true"; $env:GENERATE_SOURCEMAP="false"; npm run build
$env:CI="true"; npm test -- --watchAll=false
```

### Results
- **Production Build (`npm run build`):** Compiled successfully with 0 errors and 0 warnings (`main.c4589ada.js`: `101.02 kB` gzipped).
- **Jest Component Test (`npm test`):** `PASS src/App.test.js` (`1 passed, 1 total` in `3.69 s`).

---

## 3. Live Server Smoke Test & Measured Memory Usage

### Command Executed
Started `backend/app.py` serving `frontend/build` on `127.0.0.1:10000` and tested live HTTP endpoints:
- `GET /health` → `200 OK` (`status: ok`)
- `GET /` → `200 OK` (React SPA served from same origin)
- `GET /api/forecast?symbol=TCS&horizon=5` → `200 OK`
- `GET /api/explainability?symbol=NIFTY50&horizon=5` → `200 OK`
- `POST /api/research` → `200 OK` (`answer_mode: extractive_qa`)

### Measured Footprint
- **Server Process Resident Set Size (RSS / `WorkingSetSize` via Win32 `GetProcessMemoryInfo` after loading app, FTS5/TF-IDF index, sentiment analyzer, and 7 symbol ML models):** **`179.76 MB`** (Peak RSS: **`179.76 MB`**), comfortably within the 400 MB target and 512 MB Render Free Web Service ceiling.
- **Bundled SQLite Database (`data/marketlens.db`):** `3.03 MB` (21 instruments).
- **Pretrained Model Artifacts (`models/artifacts/`, 42 files):** `6.59 MB` total.
- **Compiled Frontend Bundle (`frontend/build`):** `3.63 MB`.

---

## 4. Unresolved Local Environment Limitations
- **Local Docker Container Build (`docker build`):** Docker Desktop daemon was not running on this Windows host (`npipe:////./pipe/dockerDesktopLinuxEngine` unavailable), so `docker build` and `docker stats --no-stream` under `--memory=512m` could not be executed locally. The [.github/workflows/ci.yml](.github/workflows/ci.yml) pipeline executes the full `linux/amd64` Docker build and `--memory=512m --memory-swap=512m` container smoke test on GitHub Actions upon push.
- **Live Render URL:** Not yet deployed to Render (requires pushing to GitHub, making `ghcr.io/hariom9951/marketlens-ai` public, and creating the Render Web Service per [DEPLOYMENT.md](DEPLOYMENT.md)).
