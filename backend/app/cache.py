"""In-memory TTL response cache for the RAG chat endpoint.

Replaces Redis for local / single-instance deployments. Caches the full
RAG response (answer + sources + latency) keyed by a hash of the request
parameters so identical questions return instantly without calling the LLM.

Thread-safe, with per-entry expiry and LRU-style eviction when the entry
capacity is reached. Because it lives in-process it is fastest for local
use (no network round-trip to Redis), but it is not shared across
multiple backend workers/processes.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class _CacheEntry:
    answer: str
    sources: list[dict]
    latency_info: dict | None
    expiry: float


class ResponseCache:
    """Thread-safe in-memory TTL cache for RAG responses."""

    def __init__(self, ttl_seconds: int = 3600, max_entries: int = 10_000):
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._store: dict[str, _CacheEntry] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _key(self, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _evict_if_needed(self) -> None:
        """Remove the oldest entry when capacity is reached."""
        if len(self._store) >= self.max_entries:
            oldest = min(self._store, key=lambda k: self._store[k].expiry)
            del self._store[oldest]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(
        self,
        payload: dict[str, Any],
    ) -> tuple[str, list[dict], dict | None] | None:
        """Return cached (answer, sources, latency_info) or None on miss."""
        if self.ttl_seconds <= 0:
            return None
        key = self._key(payload)
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            if time.time() > entry.expiry:
                del self._store[key]
                self.misses += 1
                return None
            self.hits += 1
            return entry.answer, entry.sources, entry.latency_info

    def set(
        self,
        payload: dict[str, Any],
        answer: str,
        sources: list[dict],
        latency_info: dict | None,
    ) -> None:
        """Store a response in the cache."""
        if self.ttl_seconds <= 0:
            return
        key = self._key(payload)
        expiry = time.time() + self.ttl_seconds
        entry = _CacheEntry(
            answer=answer,
            sources=sources,
            latency_info=latency_info,
            expiry=expiry,
        )
        with self._lock:
            self._evict_if_needed()
            self._store[key] = entry

    def clear(self) -> int:
        """Remove all entries. Returns the number of entries deleted."""
        with self._lock:
            count = len(self._store)
            self._store.clear()
            return count

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.ttl_seconds > 0,
                "entries": len(self._store),
                "hits": self.hits,
                "misses": self.misses,
                "ttl_seconds": self.ttl_seconds,
                "max_entries": self.max_entries,
            }
