"""
Prometheus-compatible metrics for the Local RAG Assistant backend.

Generates metrics in the Prometheus text exposition format without
requiring the prometheus_client package.  Exposed via the /metrics
endpoint for scraping by Prometheus.

Metric families:
  - HTTP request count and latency by endpoint/method/status
  - RAG query count, latency, and token usage
  - Retrieval / reranking / generation latency
  - Cache hit/miss rates
  - Active sessions, documents, chunks
"""

from __future__ import annotations

import time
from functools import wraps
from threading import Lock

# ---------------------------------------------------------------------------
# In-memory metric stores
# ---------------------------------------------------------------------------

_counters: dict[str, float] = {}
_histograms: dict[str, list[float]] = {}
_gauges: dict[str, float] = {}
_label_values: dict[str, dict[tuple, float]] = {}
_lock = Lock()


def _counter(name: str, labels: dict[str, str] | None = None, value: float = 1.0):
    key = (name, tuple(sorted((labels or {}).items())))
    with _lock:
        _counters[key] = _counters.get(key, 0.0) + value


def _histogram(name: str, value: float, labels: dict[str, str] | None = None):
    key = (name, tuple(sorted((labels or {}).items())))
    with _lock:
        _histograms.setdefault(key, []).append(value)


def _gauge(name: str, value: float, labels: dict[str, str] | None = None):
    key = (name, tuple(sorted((labels or {}).items())))
    with _lock:
        _gauges[key] = float(value)


def _label(name: str, labels: dict[str, str], value: float):
    key = (name, tuple(sorted(labels.items())))
    with _lock:
        _label_values[key] = float(value)


# ---------------------------------------------------------------------------
# Public metric names (Prometheus style)
# ---------------------------------------------------------------------------

HTTP_REQUESTS_TOTAL = "http_requests_total"
HTTP_REQUEST_DURATION_SECONDS = "http_request_duration_seconds"

RAG_QUERIES_TOTAL = "rag_queries_total"
RAG_QUERY_DURATION_SECONDS = "rag_query_duration_seconds"
RAG_RETRIEVE_DURATION_SECONDS = "rag_retrieve_duration_seconds"
RAG_RERANK_DURATION_SECONDS = "rag_rerank_duration_seconds"
RAG_GENERATE_DURATION_SECONDS = "rag_generate_duration_seconds"
RAG_TOKENS_TOTAL = "rag_tokens_total"
RAG_RETRIEVED_DOCUMENTS = "rag_retrieved_documents"

CACHE_HITS_TOTAL = "cache_hits_total"
CACHE_MISSES_TOTAL = "cache_misses_total"

ACTIVE_SESSIONS = "active_sessions"
TOTAL_DOCUMENTS = "total_documents"
TOTAL_CHUNKS = "total_chunks"


# ---------------------------------------------------------------------------
# Decorators
# ---------------------------------------------------------------------------


def track_http_request(func):
    """Decorator to track HTTP request count and latency."""

    @wraps(func)
    async def wrapper(request, *args, **kwargs):
        start = time.perf_counter()
        method = request.method
        endpoint = request.url.path
        try:
            response = await func(request, *args, **kwargs)
            status_code = getattr(response, "status_code", 200)
            return response
        except Exception:
            status_code = 500
            raise
        finally:
            duration = time.perf_counter() - start
            _counter(
                HTTP_REQUESTS_TOTAL,
                {
                    "method": method,
                    "endpoint": endpoint,
                    "status_code": str(status_code),
                },
            )
            _histogram(
                HTTP_REQUEST_DURATION_SECONDS,
                duration,
                {"method": method, "endpoint": endpoint},
            )

    return wrapper


def track_rag_query(func):
    """Decorator to track RAG query metrics."""

    @wraps(func)
    async def wrapper(*args, **kwargs):
        start = time.perf_counter()
        search_mode = kwargs.get("search_mode", "unknown")
        agent_mode = kwargs.get("agent_mode", False)
        try:
            result = await func(*args, **kwargs)
            return result
        finally:
            duration = time.perf_counter() - start
            _counter(
                RAG_QUERIES_TOTAL,
                {"search_mode": search_mode, "agent_mode": str(agent_mode)},
            )
            _histogram(RAG_QUERY_DURATION_SECONDS, duration)

    return wrapper


# ---------------------------------------------------------------------------
# Prometheus text exposition output
# ---------------------------------------------------------------------------


def _escape_label(value: str) -> str:
    """Escape a label value for Prometheus text format."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_metric(
    name: str,
    help_text: str,
    metric_type: str,
    samples: list[tuple[dict[str, str] | None, float]],
    unit: str = "",
) -> str:
    lines = [f"# HELP {name} {help_text}", f"# TYPE {name} {metric_type}"]
    for labels, value in samples:
        if labels:
            label_str = (
                "{"
                + ",".join(
                    f'{k}="{_escape_label(v)}"' for k, v in sorted(labels.items())
                )
                + "}"
            )
        else:
            label_str = ""
        lines.append(f"{name}{label_str} {value}{unit}")
    return "\n".join(lines)


def prometheus_output() -> str:
    """Return the latest Prometheus metrics payload as a string."""
    sections: list[str] = []

    # Counters
    counter_samples: dict[str, list[tuple[dict[str, str] | None, float]]] = {}
    for (name, labels), value in _counters.items():
        counter_samples.setdefault(name, []).append((dict(labels), value))

    for name in sorted(counter_samples):
        sections.append(
            _format_metric(
                name,
                f"Total count of {name}.",
                "counter",
                counter_samples[name],
            )
        )

    # Histograms
    hist_samples: dict[str, list[tuple[dict[str, str] | None, list[float]]]] = {}
    for (name, labels), values in _histograms.items():
        hist_samples.setdefault(name, []).append((dict(labels), values))

    for name in sorted(hist_samples):
        bucket_samples: dict[str, list[tuple[dict[str, str] | None, float]]] = {}
        for labels, values in hist_samples[name]:
            # Use fixed buckets
            buckets = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
            le_counts = {b: 0 for b in buckets}
            for v in values:
                for b in buckets:
                    if v <= b:
                        le_counts[b] += 1
            for b in buckets:
                bucket_samples.setdefault(name, []).append(
                    (dict(labels) | {"le": str(b)}, float(le_counts[b]))
                )
            bucket_samples.setdefault(name, []).append(
                (dict(labels) | {"le": "+Inf"}, float(len(values)))
            )
            # sum and count
            bucket_samples.setdefault(f"{name}_sum", []).append(
                (dict(labels), sum(values))
            )
            bucket_samples.setdefault(f"{name}_count", []).append(
                (dict(labels), float(len(values)))
            )

        # Emit histogram buckets first
        for bname in sorted(bucket_samples):
            sections.append(
                _format_metric(
                    bname,
                    f"Histogram of {bname}.",
                    "histogram"
                    if not bname.endswith(("_sum", "_count"))
                    else "counter",
                    bucket_samples[bname],
                )
            )

    # Gauges
    for name in sorted(_gauges):
        sections.append(
            _format_metric(
                name,
                f"Current value of {name}.",
                "gauge",
                [(None, _gauges[name])],
            )
        )

    return "\n".join(sections) + "\n"


# ---------------------------------------------------------------------------
# Convenience setters (used by services)
# ---------------------------------------------------------------------------


def set_active_sessions(count: int):
    _gauge(ACTIVE_SESSIONS, float(count))


def set_total_documents(count: int):
    _gauge(TOTAL_DOCUMENTS, float(count))


def set_total_chunks(count: int):
    _gauge(TOTAL_CHUNKS, float(count))


def cache_hit(cache_type: str = "response"):
    _counter(CACHE_HITS_TOTAL, {"cache_type": cache_type})


def cache_miss(cache_type: str = "response"):
    _counter(CACHE_MISSES_TOTAL, {"cache_type": cache_type})


def rag_tokens(token_type: str, count: int):
    _counter(RAG_TOKENS_TOTAL, {"type": token_type}, value=float(count))


def rag_retrieved_docs(count: int):
    _histogram(RAG_RETRIEVED_DOCUMENTS, float(count))
