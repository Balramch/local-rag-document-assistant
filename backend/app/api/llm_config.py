"""
User LLM configuration API endpoints.

Allows users to configure their own LLM provider API keys (OpenAI,
Anthropic, Google, or any OpenAI-compatible endpoint) and use them
instead of the local vLLM server.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/api/llm-config", tags=["LLM Configuration"])


def _get_memory(request: Request):
    memory = request.app.state.chat_memory
    if memory is None:
        raise HTTPException(
            status_code=503,
            detail="Chat memory store is not initialized.",
        )
    return memory


def _current_user(request: Request) -> dict:
    user = getattr(request.state, "current_user", None)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


@router.get("")
def get_llm_config(request: Request):
    """Get the user's configured models without exposing their API keys."""
    memory = _get_memory(request)
    user = _current_user(request)

    configs = memory.list_llm_profiles(user["user_id"])
    response = {"configured": bool(configs), "configs": configs}
    if len(configs) == 1:
        response.update(configs[0])
    return response


@router.post("")
async def save_llm_config(request: Request):
    """Add or update a user's encrypted provider/model configuration."""
    memory = _get_memory(request)
    user = _current_user(request)

    body = await request.json()
    provider = body.get("provider")
    api_key = body.get("api_key")
    model_name = body.get("model_name")
    base_url = body.get("base_url")
    config_id = body.get("config_id")

    if not provider or not api_key or not model_name:
        raise HTTPException(
            status_code=400,
            detail="provider, api_key, and model_name are required.",
        )

    valid_providers = {"openai", "anthropic", "google", "groq", "custom"}
    if provider not in valid_providers:
        raise HTTPException(
            status_code=400,
            detail=f"provider must be one of: {', '.join(valid_providers)}",
        )

    # Get SECRET_KEY for encryption
    secret_key = (
        request.app.state.secret_key
        if hasattr(request.app.state, "secret_key")
        else "default-secret-change-me"
    )

    try:
        result = memory.save_llm_profile(
            user_id=user["user_id"],
            provider=provider,
            api_key=api_key,
            model_name=model_name,
            base_url=base_url,
            config_id=config_id,
            secret_key=secret_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save LLM config: {exc}",
        ) from exc

    # Remove the decrypted key if it was returned
    result.pop("_api_key", None)
    return {"configured": True, **result}


@router.delete("/{config_id}")
def delete_llm_profile(config_id: str, request: Request):
    """Delete one of the current user's configured models."""
    memory = _get_memory(request)
    user = _current_user(request)

    deleted = memory.delete_llm_profile(user["user_id"], config_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="LLM configuration not found.")

    configs = memory.list_llm_profiles(user["user_id"])
    return {"configured": bool(configs), "config_id": config_id}


@router.delete("")
def delete_llm_config(request: Request):
    """Delete all of the user's LLM API key configurations."""
    memory = _get_memory(request)
    user = _current_user(request)

    deleted = memory.delete_llm_config(user["user_id"])
    if not deleted:
        return {"configured": False, "message": "No configuration found."}
    return {"configured": False, "message": "LLM configuration deleted."}
