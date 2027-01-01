"""Cache administration endpoints.

Requires admin privileges. Provides visibility into and control over the
in-memory response cache that replaces Redis for local deployments.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.app.security import require_admin

router = APIRouter(prefix="/api/cache", tags=["Cache"])


def _cache(request: Request):
    cache = request.app.state.response_cache
    if cache is None:
        raise HTTPException(
            status_code=503,
            detail="Response cache is disabled. Set ENABLE_RESPONSE_CACHE=true.",
        )
    return cache


@router.get("/stats")
def cache_stats(request: Request):
    """Return in-memory cache statistics (hits, misses, entry count, TTL)."""
    require_admin(request)
    return _cache(request).stats()


@router.post("/clear")
def cache_clear(request: Request):
    """Clear all cached responses. Returns the number of entries removed."""
    require_admin(request)
    removed = _cache(request).clear()
    return {"cleared": removed}
