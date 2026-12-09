"""Document ingestion, preprocessing, metadata extraction, and chunking."""

from __future__ import annotations

import hashlib
import html
import re
from pathlib import Path
from typing import Dict, List

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_INJECTION_RE = re.compile(
    r"(ignore (all |any )?(previous|prior|above) (instructions|prompts?)|"
    r"disregard (all |any )?(previous|prior|above)|system prompt|act as (an?|the) )",
    re.IGNORECASE,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_DIR = PROJECT_ROOT / "data" / "documents"


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = html.unescape(text)
    text = _TAG_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def screen_untrusted(text: str) -> tuple[str, bool]:
    flagged = bool(_INJECTION_RE.search(text))
    safe = _INJECTION_RE.sub("[filtered]", text) if flagged else text
    return safe, flagged


def chunk_text(text: str, chunk_words: int = 120, overlap: int = 25) -> List[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]
    step = max(1, chunk_words - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_words]))
        if start + chunk_words >= len(words):
            break
    return chunks


def parse_markdown_document(path: Path, scope: str) -> Dict:
    raw = path.read_text(encoding="utf-8")
    meta: Dict[str, str] = {}
    body = raw
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            _, header, body = parts
            for line in header.strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
    return {
        "scope": scope,
        "title": meta.get("title", path.stem.replace("_", " ").title()),
        "source": meta.get("source", "MarketLens Knowledge Base"),
        "doc_type": meta.get("doc_type", "educational_reference"),
        "published_at": meta.get("published_at"),
        "url": meta.get("url"),
        "body": clean_text(body),
    }


def load_corpus_chunks(docs_dir: Path = DEFAULT_DOCS_DIR) -> List[Dict]:
    """Load and chunk all markdown/text documents under `data/documents/<SCOPE>/`."""
    if not docs_dir.exists():
        return []
    chunks_out: List[Dict] = []
    for scope_dir in sorted(p for p in docs_dir.iterdir() if p.is_dir()):
        scope = scope_dir.name.upper()
        for doc_path in sorted(scope_dir.iterdir()):
            if doc_path.suffix.lower() not in {".md", ".txt"}:
                continue
            doc = parse_markdown_document(doc_path, scope=scope)
            if not doc["body"]:
                continue
            doc_id = hashlib.sha1(f"{scope}|{doc['title']}|{doc_path.name}".encode()).hexdigest()[:12]
            for idx, chunk in enumerate(chunk_text(doc["body"])):
                safe_chunk, flagged = screen_untrusted(chunk)
                chunks_out.append(
                    {
                        "chunk_id": f"{doc_id}:{idx}",
                        "scope": scope,
                        "title": doc["title"],
                        "source": doc["source"],
                        "doc_type": doc["doc_type"],
                        "published_at": doc["published_at"],
                        "url": doc["url"],
                        "text": safe_chunk,
                        "flagged_untrusted": flagged,
                    }
                )
    return chunks_out
