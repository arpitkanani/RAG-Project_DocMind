import asyncio
import os
import time
from collections import OrderedDict
from typing import Callable, Optional, Tuple

from fastapi import HTTPException, Request

from src.logger import logging

# Maximum tracked keys in memory to prevent memory exhaustion DoS
MAX_TRACKED_IPS = 10000


class SlidingWindowLimiter:
    """
    Concurrency-safe, bounded in-memory sliding window rate limiter.
    Uses asyncio.Lock for race-condition prevention and an OrderedDict
    bounded to MAX_TRACKED_IPS to guarantee deterministic, finite memory usage.
    """

    def __init__(self, max_entries: int = MAX_TRACKED_IPS):
        self._entries: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = asyncio.Lock()
        self._max_entries = max_entries

    async def check(self, key: str, max_requests: int, window_seconds: int) -> Tuple[bool, int]:
        now = time.time()
        cutoff = now - window_seconds

        async with self._lock:
            # Periodic bounded LRU eviction
            if len(self._entries) > self._max_entries:
                # Evict oldest 1,000 keys
                for _ in range(min(1000, len(self._entries))):
                    self._entries.popitem(last=False)

            timestamps = self._entries.get(key, [])
            # Prune expired timestamps
            valid_timestamps = [t for t in timestamps if t > cutoff]

            if len(valid_timestamps) >= max_requests:
                # Calculate remaining time before oldest request in window expires
                oldest_in_window = valid_timestamps[0]
                retry_after = max(1, int(oldest_in_window + window_seconds - now))
                self._entries[key] = valid_timestamps
                self._entries.move_to_end(key)
                return False, retry_after

            valid_timestamps.append(now)
            self._entries[key] = valid_timestamps
            self._entries.move_to_end(key)
            return True, 0


_global_limiter = SlidingWindowLimiter()


def get_client_ip(request: Request) -> str:
    """
    Safely resolves client IP.
    Inspects X-Forwarded-For ONLY if direct client IP is in TRUSTED_PROXIES.
    Otherwise returns direct socket client host to prevent header spoofing.
    """
    trusted_raw = os.getenv("TRUSTED_PROXIES", "").strip()
    trusted_proxies = {p.strip() for p in trusted_raw.split(",") if p.strip()}
    direct_ip = request.client.host if request.client else "127.0.0.1"

    if direct_ip in trusted_proxies:
        x_forwarded_for = request.headers.get("x-forwarded-for")
        if x_forwarded_for:
            return x_forwarded_for.split(",")[0].strip()

    return direct_ip


def rate_limit(max_requests: int, window_seconds: int, scope: str = "") -> Callable:
    """
    FastAPI dependency factory enforcing rate limits on endpoints.
    Returns HTTP 429 Too Many Requests with a Retry-After header.
    """
    async def dependency(request: Request):
        client_ip = get_client_ip(request)
        key = f"{scope}:{client_ip}" if scope else f"{request.url.path}:{client_ip}"
        allowed, retry_after = await _global_limiter.check(key, max_requests, window_seconds)
        if not allowed:
            logging.warning("Rate limit exceeded for %s on %s (retry_after=%ds)", client_ip, request.url.path, retry_after)
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please slow down and try again.",
                headers={"Retry-After": str(retry_after)},
            )

    return dependency
