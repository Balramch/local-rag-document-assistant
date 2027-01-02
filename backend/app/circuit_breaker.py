"""Simple circuit breaker for external LLM calls.

States:
  * closed   — calls pass through; failures increment the error counter.
  * open     — calls are rejected immediately for ``open_duration`` seconds.
  * half_open — one trial call is allowed; success closes, failure re-opens.
"""

from __future__ import annotations

import enum
import time
from threading import Lock


class CircuitState(str, enum.Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """A thread-safe circuit breaker wrapping a synchronous callable."""

    def __init__(
        self,
        failure_threshold: int = 5,
        open_duration: float = 30.0,
        half_open_max_calls: int = 1,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.open_duration = open_duration
        self.half_open_max_calls = half_open_max_calls

        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at: float | None = None
        self._half_open_calls = 0
        self._lock = Lock()

    def call(self, func, *args, **kwargs):
        """Execute ``func(*args, **kwargs)`` through the breaker.

        Raises ``CircuitOpenError`` when the circuit is open.
        Propagates the original exception from ``func`` on failure.
        """
        with self._lock:
            if self._state == CircuitState.OPEN:
                if time.monotonic() - self._opened_at >= self.open_duration:
                    self._state = CircuitState.HALF_OPEN
                    self._half_open_calls = 0
                else:
                    raise CircuitOpenError(
                        f"Circuit breaker is open. Retry after {self.open_duration}s."
                    )

            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_calls >= self.half_open_max_calls:
                    raise CircuitOpenError(
                        "Circuit breaker is half-open; trial call already in flight."
                    )
                self._half_open_calls += 1

        try:
            result = func(*args, **kwargs)
        except Exception:
            self._record_failure()
            raise
        else:
            self._record_success()
            return result

    def _record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._state == CircuitState.HALF_OPEN:
                self._open()
            elif self._failures >= self.failure_threshold:
                self._open()

    def _record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._half_open_calls = 0
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.CLOSED

    def _open(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = time.monotonic()

    @property
    def state(self) -> CircuitState:
        with self._lock:
            if self._state == CircuitState.OPEN:
                if (
                    self._opened_at is not None
                    and time.monotonic() - self._opened_at >= self.open_duration
                ):
                    self._state = CircuitState.HALF_OPEN
                    self._half_open_calls = 0
            return self._state

    @property
    def failures(self) -> int:
        with self._lock:
            return self._failures


class CircuitOpenError(RuntimeError):
    """Raised when the circuit breaker is open and the call is rejected."""


# Module-level singleton for LLM backend calls.
llm_circuit_breaker: CircuitBreaker | None = None


def init_llm_circuit_breaker(
    failure_threshold: int = 5, open_duration: float = 30.0
) -> None:
    global llm_circuit_breaker
    llm_circuit_breaker = CircuitBreaker(
        failure_threshold=failure_threshold, open_duration=open_duration
    )
