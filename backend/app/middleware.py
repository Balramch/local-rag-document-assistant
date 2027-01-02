"""HTTP middleware: correlation IDs, rate limiting, request timing.

All middleware is added to the FastAPI app in ``backend/app/main.py``.
"""

from __future__ import annotations

import time
from typing import Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from backend.app.logging import get_correlation_id, set_correlation_id
from backend.app.logging import get_logger
from backend.app.rate_limit import rate_limiter

logger = get_logger("middleware")


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Ensure every request has a correlation ID propagated in logs and headers."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        cid = request.headers.get("X-Request-ID") or request.headers.get(
            "X-Correlation-ID"
        )
        if not cid:
            import uuid

            cid = str(uuid.uuid4())
        set_correlation_id(cid)

        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "Unhandled exception during request",
                extra={"method": request.method, "path": str(request.url.path)},
            )
            raise
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 1)
            logger.info(
                "Request completed",
                extra={
                    "method": request.method,
                    "path": str(request.url.path),
                    "duration_ms": duration_ms,
                    "status_code": getattr(response, "status_code", 0),
                },
            )

        response.headers["X-Request-ID"] = cid
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Token-bucket rate limiting per authenticated user (or anonymous IP).

    Only applies to mutating endpoints (/api/chat/*, /api/documents/upload).
    Read-only endpoints are excluded.
    """

    MUTATING_PREFIXES = ("/api/chat", "/api/documents/upload")

    def __init__(self, app, requests_per_minute: int = 60) -> None:
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.rate = requests_per_minute / 60.0  # tokens per second
        self.capacity = requests_per_minute

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path

        # Only enforce on mutating endpoints.
        if not any(path.startswith(p) for p in self.MUTATING_PREFIXES):
            return await call_next(request)

        if rate_limiter is None:
            return await call_next(request)

        # Client key: authenticated user_id, else client host.
        user = getattr(request.state, "current_user", None)
        client_key = (
            str(user.get("user_id", "anonymous")) if user else request.client.host
        )

        allowed, remaining = rate_limiter.allow(client_key)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded. Please slow down.",
                    "retry_after_seconds": 60,
                },
                headers={
                    "Retry-After": "60",
                    "X-RateLimit-Remaining": "0",
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Remaining"] = str(int(remaining))
        return response


class RequestTimingMiddleware(BaseHTTPMiddleware):
    """Add ``X-Response-Time`` header to every response."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 1)
        response.headers["X-Response-Time"] = f"{duration_ms}ms"
        return response
