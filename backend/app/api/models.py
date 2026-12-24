
import json
import os

from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastapi import APIRouter, HTTPException


router = APIRouter(prefix="/api", tags=["Models"])

# Ollama local API
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434"
)


@router.get("/models")
def get_available_models():
    """
    Retrieve all locally installed Ollama models.

    Ollama endpoint:
        GET /api/tags
    """

    url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags"

    request = Request(
        url,
        headers={"Accept": "application/json"},
        method="GET",
    )

    try:
        with urlopen(request, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))

    except HTTPError as error:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama returned HTTP {error.code}",
        )

    except (URLError, TimeoutError, OSError):
        raise HTTPException(
            status_code=503,
            detail=(
                "Cannot connect to Ollama. "
                "Check whether Ollama is running on port 11434."
            ),
        )

    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(
            status_code=502,
            detail="Ollama returned an invalid JSON response.",
        )

    models = []

    for model in payload.get("models", []):
        model_name = model.get("name") or model.get("model")

        if not model_name:
            continue

        models.append({
            "name": model_name,
            "size": model.get("size"),
            "modified_at": model.get("modified_at"),
        })

    models.sort(key=lambda model: model["name"])

    return {
        "total": len(models),
        "models": models,
    }
