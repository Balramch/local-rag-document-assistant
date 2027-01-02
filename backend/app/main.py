import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.app.api.auth import router as auth_router
from backend.app.api.cache import router as cache_router
from backend.app.api.chat import router as chat_router
from backend.app.api.documents import process_queued_upload
from backend.app.api.documents import router as documents_router
from backend.app.api.llm_config import router as llm_config_router
from backend.app.api.models import router as models_router
from backend.app.api.users import router as users_router
from backend.app.cache import ResponseCache
from backend.app.circuit_breaker import init_llm_circuit_breaker, llm_circuit_breaker
from backend.app.logging import get_logger, setup_logging
from backend.app.memory import ChatMemory
from backend.app.metrics import (
    HTTP_REQUEST_DURATION_SECONDS,
    HTTP_REQUESTS_TOTAL,
    _counter,
    _histogram,
    prometheus_output,
)
from backend.app.middleware import (
    CorrelationIdMiddleware,
    RateLimitMiddleware,
    RequestTimingMiddleware,
)
from backend.app.rate_limit import init_rate_limiter, rate_limiter
from backend.app.security import hash_auth_token, require_admin
from backend.app.services.ingestion_queue import IngestionQueue
from backend.app.services.rag_service import RAGService
from config import config
from config import reload as config_reload
from src.ingestion import DocumentIngestion
from src.rag import RAGApplication

logger = get_logger("app")

# Configure structured logging as soon as the module is imported.
setup_logging(level=os.getenv("LOG_LEVEL", "info"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize RAG components once when FastAPI starts.

    Runs in degraded mode when no LLM backend (Ollama/vLLM) is reachable:
    auth, documents, health checks, and metrics all work, but chat endpoints
    return a clear "LLM backend unavailable" error.
    """

    logger.info("Initialising document ingestion...")
    ingestion = DocumentIngestion()

    # Store the ingestion service for document management APIs.
    app.state.ingestion = ingestion

    # Reuse the existing ChromaDB collection.
    # Do not call ingestion.run() here because it may duplicate
    # legacy documents or change the existing index.
    app.state.vector_store = ingestion.vector_store

    logger.info("Initialising chat memory (SQLite)...")
    chat_memory = ChatMemory(db_path=os.getenv("CHAT_HISTORY_DB_PATH"))
    app.state.chat_memory = chat_memory

    async def process_upload_job(job: dict) -> None:
        await process_queued_upload(job, ingestion, chat_memory)

    ingestion_queue = IngestionQueue(chat_memory, process_upload_job)
    app.state.ingestion_queue = ingestion_queue
    await ingestion_queue.start()

    # In-memory response cache (replaces Redis for local/single-instance use).
    # Disabled when ENABLE_RESPONSE_CACHE != "true".
    response_cache = (
        ResponseCache(
            ttl_seconds=int(os.getenv("RESPONSE_CACHE_TTL", "3600")),
        )
        if os.getenv("ENABLE_RESPONSE_CACHE", "false").lower() == "true"
        else None
    )
    app.state.response_cache = response_cache
    if response_cache is not None:
        logger.info(
            "In-memory response cache enabled",
            extra={"ttl_seconds": response_cache.ttl_seconds},
        )
    else:
        logger.info("In-memory response cache disabled.")

    # Store secret key for LLM config encryption
    app.state.secret_key = os.getenv(
        "SECRET_KEY", "default-secret-change-me-in-production"
    )

    # --- Rate limiter (local, in-memory) ---
    init_rate_limiter(
        rate=float(os.getenv("RATE_LIMIT_REQUESTS_PER_MINUTE", "60")) / 60.0,
        capacity=int(os.getenv("RATE_LIMIT_REQUESTS_PER_MINUTE", "60")),
    )
    logger.info(
        "Rate limiter initialised",
        extra={
            "requests_per_minute": os.getenv("RATE_LIMIT_REQUESTS_PER_MINUTE", "60")
        },
    )

    # --- Circuit breaker for LLM backend calls ---
    init_llm_circuit_breaker(
        failure_threshold=int(os.getenv("CIRCUIT_FAILURE_THRESHOLD", "5")),
        open_duration=float(os.getenv("CIRCUIT_OPEN_DURATION", "30")),
    )

    # --- RAG application & service (may be None in degraded mode) ---
    rag_application = None
    rag_service = None
    try:
        logger.info("Initialising RAG application...")
        rag_application = RAGApplication(ingestion.vector_store)
        logger.info("Initialising RAG service...")
        rag_service = RAGService(rag_application)
        logger.info("RAG service initialised successfully!")
    except Exception as exc:
        logger.exception(
            "RAG service failed to initialise — running in degraded mode",
            extra={"error": str(exc)},
        )
        app.state.rag_degraded = True
    else:
        app.state.rag_degraded = False

    app.state.rag_application = rag_application
    app.state.rag_service = rag_service

    yield

    await ingestion_queue.stop()
    logger.info("FastAPI shutting down...")


app = FastAPI(
    title="Local RAG Document Assistant",
    description="Local-first RAG chatbot API",
    version="1.0.0",
    lifespan=lifespan,
)


PUBLIC_AUTH_PATHS = {
    "/api/auth/setup-status",
    "/api/auth/setup",
    "/api/auth/login",
    "/api/auth/signup",
}


@app.middleware("http")
async def authenticate_api_requests(request: Request, call_next):
    if (
        request.method == "OPTIONS"
        or not request.url.path.startswith("/api/")
        or request.url.path in PUBLIC_AUTH_PATHS
    ):
        return await call_next(request)

    authorization = request.headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return JSONResponse(
            status_code=401,
            content={"detail": "Authentication required."},
        )

    memory = getattr(request.app.state, "chat_memory", None)
    if memory is None:
        return JSONResponse(
            status_code=503,
            content={"detail": "Chat memory store is not initialized."},
        )

    user = await run_in_threadpool(
        memory.get_user_for_token,
        hash_auth_token(token.strip()),
    )
    if user is None:
        return JSONResponse(
            status_code=401,
            content={"detail": "Your session is invalid or has expired."},
        )

    request.state.current_user = user
    return await call_next(request)


_cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Observability middleware (order matters: outermost first) ---
app.add_middleware(RequestTimingMiddleware)  # outermost: measures total time
app.add_middleware(RateLimitMiddleware)  # rate limit on mutating endpoints
app.add_middleware(CorrelationIdMiddleware)  # correlation ID + request logging


@app.middleware("http")
async def track_request_metrics(request: Request, call_next):
    """Track HTTP request count and latency for Prometheus."""
    start = time.perf_counter()
    method = request.method
    endpoint = request.url.path
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    except Exception:
        status_code = 500
        raise
    finally:
        duration = time.perf_counter() - start
        _counter(
            HTTP_REQUESTS_TOTAL,
            {"method": method, "endpoint": endpoint, "status_code": str(status_code)},
        )
        _histogram(
            HTTP_REQUEST_DURATION_SECONDS,
            duration,
            {"method": method, "endpoint": endpoint},
        )


# Register API routers.
app.include_router(auth_router)
app.include_router(users_router)
app.include_router(chat_router)
app.include_router(cache_router)
app.include_router(models_router)
app.include_router(documents_router)
app.include_router(llm_config_router)


@app.get("/")
def root():
    return {"message": "Local RAG Document Assistant API"}


@app.get("/health")
def health(request: Request):

    # ------------------------------------------------------------------
    # Check LLM backend connectivity (Ollama for local, vLLM for
    # staging/production).
    # ------------------------------------------------------------------
    from config import config

    llm_status = "unavailable"
    try:
        import json
        from urllib.request import Request as UrlRequest
        from urllib.request import urlopen

        if config.use_ollama:
            # Ollama: GET /api/tags lists installed models
            url = f"{config.ollama_base_url.rstrip('/')}/api/tags"
        else:
            # vLLM: GET /v1/models lists served models
            url = f"{config.vllm_base_url.rstrip('/')}/v1/models"

        req = UrlRequest(
            url,
            headers={"Accept": "application/json"},
            method="GET",
        )
        with urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if config.use_ollama:
            models = payload.get("models", [])
        else:
            models = payload.get("data", [])
        llm_status = "healthy" if models else "no_models"
    except Exception:  # noqa: BLE001
        llm_status = "unavailable"

    # Check ChromaDB connectivity.
    chromadb_status = "unavailable"
    try:
        vector_store = request.app.state.vector_store
        vector_store.get(include=["metadatas"], limit=1)
        chromadb_status = "healthy"
    except Exception:  # noqa: BLE001
        chromadb_status = "unavailable"

    # Check chat memory (SQLite).
    memory_status = "unavailable"
    try:
        memory = request.app.state.chat_memory
        memory.list_sessions()
        memory_status = "healthy"
    except Exception:  # noqa: BLE001
        memory_status = "unavailable"

    all_healthy = chromadb_status == "healthy" and memory_status == "healthy"

    # Circuit breaker state for LLM backend.
    cb_state = "n/a"
    cb_failures = 0
    if llm_circuit_breaker is not None:
        cb_state = llm_circuit_breaker.state.value
        cb_failures = llm_circuit_breaker.failures

    # Rate limiter status.
    rate_limit_status = "disabled"
    if rate_limiter is not None:
        rate_limit_status = "enabled"

    # LLM is optional — users can add their own model via the UI.
    # The backend starts in degraded mode without an LLM backend configured.
    degraded = getattr(request.app.state, "rag_degraded", False)
    return JSONResponse(
        status_code=200,
        content={
            "status": "healthy" if all_healthy and not degraded else "degraded",
            "degraded": degraded,
            "llm": llm_status,
            "llm_backend": "ollama" if config.use_ollama else "vllm",
            "circuit_breaker": cb_state,
            "circuit_breaker_failures": cb_failures,
            "chromadb": chromadb_status,
            "chat_memory": memory_status,
            "rate_limit": rate_limit_status,
        },
    )


@app.get("/metrics", tags=["Monitoring"])
def metrics():
    """Prometheus metrics endpoint.

    Scrape this endpoint from Prometheus to collect HTTP, RAG,
    cache, and system metrics.
    """
    return PlainTextResponse(
        content=prometheus_output(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


class ReloadModelsRequest(BaseModel):
    """Request to reload models and configuration from environment."""

    confirm: bool = Field(
        False,
        description=(
            "Set to true to confirm that you understand changing the "
            "embedding model may require re-indexing documents."
        ),
    )


class ReloadModelsResponse(BaseModel):
    config: dict
    ingestion: dict
    rag: dict


@app.post(
    "/admin/reload-models",
    response_model=ReloadModelsResponse,
    tags=["Admin"],
)
async def reload_models(
    body: ReloadModelsRequest,
    request: Request,
):
    """
    Hot-swap models and configuration without restarting the server.

    Requires administrator privileges.  Re-reads environment variables,
    re-initializes the embedding model, LLM, and reranker, and rebuilds
    the ChromaDB collection if the embedding dimension changed.

    Warning: changing the embedding model changes the vector dimension.
    Existing indexed documents must be re-embedded (call
    ``POST /admin/reindex`` or restart ingestion) for retrieval to work
    correctly with the new model.
    """

    require_admin(request)

    if not body.confirm:
        raise HTTPException(
            status_code=400,
            detail=(
                "Set confirm=true to acknowledge that changing models "
                "may require re-indexing documents."
            ),
        )

    # Re-read environment variables into config.
    config_reload()

    # Re-initialize ingestion (embeddings + ChromaDB).
    ingestion_result = await run_in_threadpool(
        request.app.state.ingestion.reload_models
    )

    # Re-initialize RAG application (LLM + reranker).
    rag_result = await run_in_threadpool(
        request.app.state.rag_service.rag.reload_models
    )

    return {
        "config": {
            "llm_model": config.llm_model,
            "embedding_model": config.embedding_model,
            "reranker_model": config.reranker_model,
        },
        "ingestion": ingestion_result,
        "rag": rag_result,
    }
