from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.api import chat as chat_api
from backend.app.api.auth import router as auth_router
from backend.app.api.llm_config import router as llm_config_router
from backend.app.main import authenticate_api_requests
from backend.app.memory import ChatMemory
from backend.app.schemas.chat import ChatRequest

SECRET_KEY = "test-llm-config-secret"


def _client(memory: ChatMemory) -> TestClient:
    app = FastAPI()
    app.state.chat_memory = memory
    app.state.secret_key = SECRET_KEY
    app.middleware("http")(authenticate_api_requests)
    app.include_router(auth_router)
    app.include_router(llm_config_router)
    return TestClient(app)


def _create_user(client: TestClient) -> tuple[str, str]:
    response = client.post(
        "/api/auth/setup",
        json={
            "name": "LLM Config Test",
            "email": "llm-config@example.com",
            "password": "llm-config-test-password",
        },
    )
    assert response.status_code == 201
    data = response.json()
    return data["user"]["user_id"], data["token"]


def test_profiles_support_multiple_models_without_exposing_api_keys(tmp_path):
    memory = ChatMemory(tmp_path / "llm-config.db")
    with _client(memory) as client:
        user_id, token = _create_user(client)
        headers = {"Authorization": f"Bearer {token}"}

        openai = client.post(
            "/api/llm-config",
            headers=headers,
            json={
                "provider": "openai",
                "api_key": "openai-test-secret",
                "model_name": "gpt-4o-mini",
            },
        )
        anthropic = client.post(
            "/api/llm-config",
            headers=headers,
            json={
                "provider": "anthropic",
                "api_key": "anthropic-test-secret",
                "model_name": "claude-3-5-haiku-latest",
            },
        )

        assert openai.status_code == 200
        assert anthropic.status_code == 200
        openai_id = openai.json()["config_id"]
        anthropic_id = anthropic.json()["config_id"]

        listed = client.get("/api/llm-config", headers=headers)
        assert listed.status_code == 200
        data = listed.json()
        assert data["configured"] is True
        assert {config["config_id"] for config in data["configs"]} == {
            openai_id,
            anthropic_id,
        }
        assert "openai-test-secret" not in listed.text
        assert "anthropic-test-secret" not in listed.text

        selected = chat_api._selected_llm_config(
            memory,
            ChatRequest(message="Test", model=f"custom:{anthropic_id}"),
            user_id,
            SECRET_KEY,
        )
        assert selected["model_name"] == "claude-3-5-haiku-latest"
        assert selected["_api_key"] == "anthropic-test-secret"

        deleted = client.delete(
            f"/api/llm-config/{openai_id}",
            headers=headers,
        )
        assert deleted.status_code == 200
        remaining = client.get("/api/llm-config", headers=headers).json()
        assert [config["config_id"] for config in remaining["configs"]] == [
            anthropic_id
        ]


def test_profiles_migrate_from_single_config_storage(tmp_path):
    database_path = tmp_path / "legacy-llm-config.db"
    memory = ChatMemory(database_path)
    memory.set_llm_config(
        user_id="legacy-user",
        provider="custom",
        api_key="legacy-test-secret",
        model_name="legacy-model",
        base_url="https://api.example.com/v1/chat/completions",
        secret_key=SECRET_KEY,
    )

    migrated_memory = ChatMemory(database_path)
    profiles = migrated_memory.list_llm_profiles("legacy-user")

    assert len(profiles) == 1
    assert profiles[0]["config_id"] == "legacy:legacy-user"
    selected = migrated_memory.get_llm_profile(
        "legacy-user",
        profiles[0]["config_id"],
        secret_key=SECRET_KEY,
    )
    assert selected["_api_key"] == "legacy-test-secret"


def test_profile_decryption_reports_when_secret_key_changed(tmp_path):
    memory = ChatMemory(tmp_path / "rotated-secret.db")
    memory.set_llm_config(
        user_id="llm-user",
        provider="openai",
        api_key="test-api-key",
        model_name="test-model",
        secret_key=SECRET_KEY,
    )

    with pytest.raises(ValueError, match="Unable to decrypt the saved API key"):
        chat_api._selected_llm_config(
            memory,
            ChatRequest(message="Test"),
            "llm-user",
            "different-production-secret",
        )


def test_custom_model_selection_rejects_unknown_profile(tmp_path):
    memory = ChatMemory(tmp_path / "missing-llm-config.db")

    with pytest.raises(Exception) as error:
        chat_api._selected_llm_config(
            memory,
            ChatRequest(message="Test", model="custom:missing-profile"),
            "user",
            SECRET_KEY,
        )
    assert getattr(error.value, "status_code", None) == 400
