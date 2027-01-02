"""In-memory token-bucket rate limiter.

Used for local development (no Redis required). Tracks one bucket per client
key (user_id or IP) and rejects requests that exceed the configured rate.
"""

from __future__ import annotations

import time
from threading import Lock
from typing import Dict


class TokenBucket:
    """A single token bucket with refill."""

    def __init__(self, rate: float, capacity: int) -> None:
        self.rate = rate  # tokens per second
        self.capacity = float(capacity)
        self.tokens = float(capacity)
        self.last_refill = time.monotonic()
        self._lock = Lock()

    def consume(self, tokens: int = 1) -> bool:
        """Try to consume ``tokens``. Returns True if allowed, False if limited."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self.last_refill
            self.last_refill = now
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)

            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False

    def remaining(self) -> float:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self.last_refill
            return min(self.capacity, self.tokens + elapsed * self.rate)


class RateLimiter:
    """Per-client-key token bucket rate limiter."""

    def __init__(self, default_rate: float = 10.0, default_capacity: int = 20) -> None:
        self.default_rate = default_rate
        self.default_capacity = default_capacity
        self._buckets: Dict[str, TokenBucket] = {}
        self._lock = Lock()

    def _get_bucket(self, key: str) -> TokenBucket:
        with self._lock:
            if key not in self._buckets:
                self._buckets[key] = TokenBucket(
                    self.default_rate, self.default_capacity
                )
            return self._buckets[key]

    def allow(self, key: str, tokens: int = 1) -> tuple[bool, float]:
        """Return ``(allowed, remaining_tokens)`` for ``key``."""
        bucket = self._get_bucket(key)
        allowed = bucket.consume(tokens)
        return allowed, bucket.remaining()

    def is_limited(self, key: str) -> bool:
        return self._get_bucket(key).remaining() < 1.0


# Module-level singleton (configured from environment in main.py).
rate_limiter: RateLimiter | None = None


def init_rate_limiter(rate: float = 10.0, capacity: int = 20) -> None:
    global rate_limiter
    rate_limiter = RateLimiter(rate, capacity)
