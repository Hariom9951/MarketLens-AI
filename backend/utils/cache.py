"""
Bounded thread-safe in-memory TTL/LRU cache.

Eliminates external Redis dependencies while protecting 512 MB RAM containers
from unbounded memory growth.
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional

from core.settings import settings

DEFAULT_TTL_STOCK = 900
DEFAULT_TTL_PRED = 3600

_lock = threading.RLock()
_cache: OrderedDict[str, tuple[str, Optional[float]]] = OrderedDict()


def is_cache_enabled() -> bool:
    return settings.CACHE_ENABLED


def get_cache(key: str) -> Optional[str]:
    if not is_cache_enabled():
        return None
    with _lock:
        entry = _cache.get(key)
        if not entry:
            return None
        value, expires_at = entry
        if expires_at is not None and time.time() > expires_at:
            _cache.pop(key, None)
            return None
        _cache.move_to_end(key)
        return value


def set_cache(key: str, value: str, ttl: Optional[int] = None) -> bool:
    if not is_cache_enabled():
        return False
    expires_at = (time.time() + ttl) if ttl else None
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
        _cache[key] = (value, expires_at)
        while len(_cache) > settings.CACHE_MAX_ENTRIES:
            _cache.popitem(last=False)
    return True


def clear_cache() -> None:
    with _lock:
        _cache.clear()


def cache_key_from(path: str, params: Dict[str, Any]) -> str:
    items = []
    for k in sorted(params.keys()):
        v = params[k]
        if isinstance(v, (dict, list)):
            v = json.dumps(v, sort_keys=True)
        items.append(f"{k}={v}")
    return f"resp:{path}?{'&'.join(items)}"


__all__ = [
    "get_cache",
    "set_cache",
    "clear_cache",
    "cache_key_from",
    "is_cache_enabled",
    "DEFAULT_TTL_STOCK",
    "DEFAULT_TTL_PRED",
]
