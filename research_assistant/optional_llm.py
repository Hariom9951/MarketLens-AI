"""
Optional local Ollama integration for users running MarketLens AI on their own machine.

Disabled by default (`OLLAMA_ENABLED=false`) so the public free-tier demo never
depends on external LLM endpoints or local model weights.
"""

from __future__ import annotations

import os
from typing import Optional

import requests


def ollama_available() -> bool:
    return os.getenv("OLLAMA_ENABLED", "false").strip().lower() in {"1", "true", "yes"}


def try_ollama_synthesize(question: str, evidence_summary: str, citations_text: str) -> Optional[str]:
    if not ollama_available():
        return None
    base_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    prompt = (
        "You are an educational financial research assistant. Answer strictly from the evidence below, "
        "cite sources as [1], [2], and never give personalized investment advice.\n\n"
        f"Evidence:\n{evidence_summary}\n\nDocuments:\n{citations_text}\n\nQuestion: {question}"
    )
    try:
        resp = requests.post(
            f"{base_url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=10.0,
        )
        if resp.status_code == 200:
            text = (resp.json().get("response") or "").strip()
            return text or None
    except Exception:
        return None
    return None
