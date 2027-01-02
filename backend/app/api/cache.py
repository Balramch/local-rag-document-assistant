"""Cache administration endpoints.

Requires admin privileges. Provides visibility into and control over the
in-memory response cache and the semantic response cache.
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


def _semantic_cache(request: Request):
    rag_service = request.app.state.rag_service
    if rag_service is None:
        raise HTTPException(
            status_code=503,
            detail="RAG service is not initialized.",
        )
    semantic_cache = getattr(rag_service, "semantic_cache", None)
    if semantic_cache is None:
        raise HTTPException(
            status_code=503,
            detail="Semantic cache is not available.",
        )
    return semantic_cache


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


@router.get("/semantic/stats")
def semantic_cache_stats(request: Request):
    """Return semantic cache statistics (entry count, TTL, threshold)."""
    require_admin(request)
    cache = _semantic_cache(request)
    return {
        "entry_count": cache.count(),
        "ttl_seconds": cache.ttl_seconds,
        "similarity_threshold": cache.similarity_threshold,
    }


@router.post("/semantic/clear")
def semantic_cache_clear(request: Request):
    """Clear all cached semantic responses. Returns the number of entries removed."""
    require_admin(request)
    cache = _semantic_cache(request)
    removed = cache.clear_expired()
    return {"cleared": removed}
