import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from fastapi import APIRouter, HTTPException

from config import config

router = APIRouter(prefix="/api", tags=["Models"])


def _fetch_ollama_models() -> list[dict]:
    """Fetch models from Ollama's /api/tags endpoint."""
    url = f"{config.ollama_base_url.rstrip('/')}/api/tags"

    request = Request(
        url,
        headers={"Accept": "application/json"},
        method="GET",
    )

    try:
        with urlopen(request, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, OSError, ValueError):
        # No LLM backend reachable — return empty list so the frontend
        # degrades gracefully (users can still add their own model via the UI).
        return []

    models = []
    for model in payload.get("models", []):
        model_name = model.get("name") or model.get("model")
        if not model_name:
            continue
        models.append(
            {
                "name": model_name,
                "size": model.get("size"),
                "modified_at": model.get("modified_at"),
            }
        )

    return models


def _fetch_vllm_models() -> list[dict]:
    """Fetch models from vLLM's /v1/models endpoint."""
    url = f"{config.vllm_base_url.rstrip('/')}/v1/models"

    request = Request(
        url,
        headers={"Accept": "application/json"},
        method="GET",
    )

    try:
        with urlopen(request, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, OSError, ValueError):
        # No LLM backend reachable — return empty list so the frontend
        # degrades gracefully (users can still add their own model via the UI).
        return []

    models = []
    for model in payload.get("data", []):
        model_name = model.get("id") or model.get("name") or model.get("model")
        if not model_name:
            continue
        models.append(
            {
                "name": model_name,
                "size": model.get("size"),
                "modified_at": model.get("modified_at"),
            }
        )

    return models


@router.get("/models")
def get_available_models():
    """
    Retrieve all locally available LLM models.

    Queries Ollama (/api/tags) when ENVIRONMENT=local,
    or vLLM (/v1/models) when ENVIRONMENT=staging/production.

    Returns an empty list when no LLM backend is configured
    (users can add their own model via the frontend UI).
    """

    # No LLM backend configured — users add their own model via the UI.
    if not config.vllm_base_url and not config.use_ollama:
        return {"total": 0, "models": []}

    if config.use_ollama:
        models = _fetch_ollama_models()
    else:
        models = _fetch_vllm_models()

    models.sort(key=lambda model: model["name"])

    return {
        "total": len(models),
        "models": models,
    }
