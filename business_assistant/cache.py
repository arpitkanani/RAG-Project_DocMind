"""
Bot-isolated in-memory caching layer for DocuVortex Business Assistant.

Design & Deployment Notes:
- Strictly keyed by `bot_id` (or `(provider, model, normalized_query)` for immutable query vectors)
  to prevent cross-tenant data leakage.
- In single-worker deployments (e.g., Azure App Service F1 `--workers 1` in `startup.sh`),
  invalidation hooks immediately purge entries on updates, uploads, status changes, or deletions.
- Multi-worker deployment limitation: In multi-worker Gunicorn/Uvicorn deployments (`--workers > 1`),
  each worker process maintains its own in-memory cache; cross-worker staleness is bounded by
  `BOT_CACHE_TTL_SEC` (60s for active bot config) unless backed by a shared store (e.g., Redis).
"""

import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional

BOT_CACHE_TTL_SEC = 60.0
MAX_BOT_CACHE_ENTRIES = 500

QUERY_EMB_CACHE_TTL_SEC = 900.0
MAX_QUERY_EMB_ENTRIES = 512

_cache_lock = threading.Lock()
_BOT_CONFIG_CACHE: OrderedDict[str, tuple[float, Dict[str, Any]]] = OrderedDict()
_QUERY_EMB_CACHE: OrderedDict[tuple[str, str, str], tuple[float, list[float]]] = OrderedDict()


def get_cached_bot(bot_id: str) -> Optional[Dict[str, Any]]:
    """Returns a shallow copy of cached bot configuration for `bot_id` if fresh."""
    if not bot_id:
        return None
    now = time.monotonic()
    with _cache_lock:
        entry = _BOT_CONFIG_CACHE.get(bot_id)
        if not entry:
            return None
        ts, data = entry
        if (now - ts) >= BOT_CACHE_TTL_SEC:
            _BOT_CONFIG_CACHE.pop(bot_id, None)
            return None
        _BOT_CONFIG_CACHE.move_to_end(bot_id)
        return dict(data)


def set_cached_bot(bot_id: str, data: Dict[str, Any]) -> None:
    """Stores a defensive copy of bot configuration strictly under `bot_id`."""
    if not bot_id or not isinstance(data, dict):
        return
    now = time.monotonic()
    with _cache_lock:
        _BOT_CONFIG_CACHE[bot_id] = (now, dict(data))
        _BOT_CONFIG_CACHE.move_to_end(bot_id)
        while len(_BOT_CONFIG_CACHE) > MAX_BOT_CACHE_ENTRIES:
            _BOT_CONFIG_CACHE.popitem(last=False)


def invalidate_bot_cache(bot_id: Optional[str] = None) -> None:
    """
    Evicts cached bot configuration and brochure RAG entries for `bot_id`
    (or clears all entries if `bot_id` is None).
    """
    with _cache_lock:
        if bot_id:
            _BOT_CONFIG_CACHE.pop(bot_id, None)
        else:
            _BOT_CONFIG_CACHE.clear()

    # Also invalidate any cached brochure RAG answers for this bot
    try:
        from business_assistant.tools.rag_tool import invalidate_bot_rag_cache
        invalidate_bot_rag_cache(bot_id)
    except Exception:
        pass


def get_cached_query_embedding(provider: str, model: str, text: str) -> Optional[list[float]]:
    """Returns cached embedding vector for an exact normalized query & embedding model."""
    norm = " ".join((text or "").strip().lower().split())
    if not norm:
        return None
    key = ((provider or "").lower(), model or "", norm)
    now = time.monotonic()
    with _cache_lock:
        entry = _QUERY_EMB_CACHE.get(key)
        if not entry:
            return None
        ts, vec = entry
        if (now - ts) >= QUERY_EMB_CACHE_TTL_SEC:
            _QUERY_EMB_CACHE.pop(key, None)
            return None
        _QUERY_EMB_CACHE.move_to_end(key)
        return vec


def set_cached_query_embedding(provider: str, model: str, text: str, vec: list[float]) -> None:
    """Caches normalized query embedding vector with bounded LRU size."""
    norm = " ".join((text or "").strip().lower().split())
    if not norm or not vec:
        return
    key = ((provider or "").lower(), model or "", norm)
    now = time.monotonic()
    with _cache_lock:
        _QUERY_EMB_CACHE[key] = (now, vec)
        _QUERY_EMB_CACHE.move_to_end(key)
        while len(_QUERY_EMB_CACHE) > MAX_QUERY_EMB_ENTRIES:
            _QUERY_EMB_CACHE.popitem(last=False)
