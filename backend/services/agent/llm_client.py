"""Optional local Ollama synthesis client (disabled by default; zero paid API keys)."""

from __future__ import annotations

from typing import Optional

from research_assistant.optional_llm import ollama_available, try_ollama_synthesize


def llm_available() -> bool:
    return ollama_available()


def synthesize(question: str, symbol: str, evidence_json: str, documents: str, history=None) -> Optional[str]:
    if not llm_available():
        return None
    return try_ollama_synthesize(question, evidence_json[:4000], documents[:4000])
