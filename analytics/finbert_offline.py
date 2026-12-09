"""
Optional Offline FinBERT Sentiment Module (ProsusAI/finbert).

NOT loaded in the 512 MB production container. Use locally during offline evaluation
or batch precomputation when `transformers` and `torch` are installed.
"""

from __future__ import annotations

from typing import Dict, List


def analyze_with_finbert(texts: List[str], model_name: str = "ProsusAI/finbert") -> List[Dict]:
    """Run FinBERT sentiment inference locally; raises ImportError if optional deps missing."""
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError(
            "FinBERT requires optional offline packages (`transformers` and `torch`), "
            "which are intentionally excluded from the 512 MB production runtime."
        ) from exc

    clf = pipeline("sentiment-analysis", model=model_name, tokenizer=model_name)
    outputs = clf(texts, truncation=True, max_length=256)
    return [
        {
            "sentiment": out["label"].lower(),
            "confidence": round(float(out["score"]), 4),
            "method": f"finbert:{model_name}",
        }
        for out in outputs
    ]
