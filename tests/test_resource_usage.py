"""Resource and memory consumption verification tests for 512 MB free-tier target."""

import os
import tracemalloc

from app import app
from core.rate_limit import reset_rate_limits


def test_runtime_inference_memory_stays_bounded():
    """Verify serving multiple endpoints & lazy model loading keeps peak Python allocation modest."""
    reset_rate_limits()
    client = app.test_client()
    tracemalloc.start()

    for sym in ("TCS", "RELIANCE", "INFY", "NIFTY50", "SENSEX", "SP500", "AAPL"):
        assert client.get(f"/api/forecast?symbol={sym}&horizon=5").status_code == 200
        assert client.get(f"/api/explainability?symbol={sym}&horizon=5").status_code == 200
        assert client.get(f"/api/history?symbol={sym}&period=1y").status_code == 200

    assert client.post("/api/research", json={"question": "What is RSI-14?", "symbol": "TCS"}).status_code == 200
    assert client.get("/api/sentiment?symbol=TCS").status_code == 200

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024 * 1024)
    # Traced Python allocation peak across 7 symbols + RAG + sentiment should remain well under 150 MB
    assert peak_mb < 150.0, f"Peak traced memory too high: {peak_mb:.2f} MB"


def test_artifact_sizes_are_compact():
    from pathlib import Path

    artifacts = list((Path(__file__).resolve().parent.parent / "models" / "artifacts").glob("*.joblib"))
    assert len(artifacts) >= 40
    total_mb = sum(os.path.getsize(p) for p in artifacts) / (1024 * 1024)
    # All 42 artifacts together should stay compact (< 15 MB)
    assert total_mb < 15.0, f"Total artifacts size too large: {total_mb:.2f} MB"
