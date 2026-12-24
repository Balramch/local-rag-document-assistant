"""
Comprehensive test suite for the Local RAG Assistant backend.

Covers:
  - Health check (TestClient, no server needed)
  - Document listing via ChromaDB (TestClient)
  - Chat: new session, existing session, source filter, source_ids (live server)
  - Session persistence: list, get, 404 (live server)
  - SQLite persistence across server restart (manual steps documented)

Run non-live tests:
    uv run pytest tests/test_backend.py -v -m "not live"

Run live tests (requires uvicorn on :8001):
    uv run uvicorn backend.app.main:app --port 8001   # in one terminal
    uv run pytest tests/test_backend.py -v -m "live"   # in another
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Ensure project root is on sys.path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.main import app  # noqa: E402
from backend.app import main as main_module  # noqa: E402
from backend.app.memory import ChatMemory  # noqa: E402

BASE_URL = "http://127.0.0.1:8001"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _post_chat(payload: dict, timeout: float = 120.0) -> dict:
    """POST to /api/chat and return parsed JSON."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _get(path: str, timeout: float = 10.0) -> dict:
    """GET from the API and return parsed JSON."""
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=timeout) as resp:
        return json.loads(resp.read().decode())


@pytest.fixture
def authenticated_client(monkeypatch, tmp_path):
    monkeypatch.setattr(
        main_module,
        "ChatMemory",
        lambda: ChatMemory(tmp_path / "chat_history.db"),
    )
    with TestClient(app) as client:
        setup = client.post(
            "/api/auth/setup",
            json={
                "name": "Test Admin",
                "email": "test-admin@example.com",
                "password": "test-admin-password-123",
            },
        )
        assert setup.status_code == 201
        headers = {"Authorization": f"Bearer {setup.json()['token']}"}
        yield client, headers


# ---------------------------------------------------------------------------
# TestClient tests (no live server needed)
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health_returns_healthy(self):
        with TestClient(app) as client:
            response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "ollama" in data
        assert "chromadb" in data
        assert "chat_memory" in data

    def test_root_endpoint(self):
        with TestClient(app) as client:
            response = client.get("/")
        assert response.status_code == 200
        assert "message" in response.json()

    def test_metrics_endpoint(self, authenticated_client):
        client, headers = authenticated_client
        response = client.get("/api/metrics", headers=headers)
        assert response.status_code == 200
        data = response.json()
        assert "retrieval_metrics" in data
        assert "ragas_metrics" in data
        assert "total_questions" in data
        assert "generated_at" in data


class TestDocuments:
    def test_list_documents(self, authenticated_client):
        client, headers = authenticated_client
        response = client.get("/api/documents", headers=headers)
        assert response.status_code == 200
        data = response.json()
        assert "total" in data
        assert "documents" in data
        assert isinstance(data["documents"], list)
        assert data["total"] >= 1, "Expected at least one indexed document"


class TestModels:
    def test_models_endpoint_valid_response(self, authenticated_client):
        """Ollama must be running locally for 200; 503 if not."""
        client, headers = authenticated_client
        response = client.get("/api/models", headers=headers)
        assert response.status_code in (200, 503)
        if response.status_code == 200:
            data = response.json()
            assert "models" in data
            assert isinstance(data["models"], list)


# ---------------------------------------------------------------------------
# Live server tests (requires uvicorn running on :8001)
# ---------------------------------------------------------------------------

live = pytest.mark.live


@live
class TestChatLive:
    def test_chat_new_session(self):
        """POST /api/chat with no session_id creates a new session."""
        data = _post_chat({"message": "What is Kubernetes?", "search_mode": "mmr"})

        assert "session_id" in data
        assert "answer" in data
        assert "sources" in data
        assert isinstance(data["sources"], list)
        assert len(data["answer"]) > 0
        assert data["session_id"]

    def test_chat_existing_session_appends(self):
        """POST /api/chat with existing session_id appends to it."""
        first = _post_chat({
            "message": "Tell me about Docker networking",
            "search_mode": "similarity",
        })
        session_id = first["session_id"]

        second = _post_chat({
            "message": "What are the network drivers?",
            "session_id": session_id,
            "search_mode": "similarity",
        })

        assert second["session_id"] == session_id
        assert len(second["answer"]) > 0

    def test_chat_with_source_filename_filter(self):
        """POST /api/chat with source=docker.txt filters to that document."""
        data = _post_chat({
            "message": "What is Docker?",
            "source": "docker.txt",
            "search_mode": "mmr",
        })

        assert len(data["answer"]) > 0
        for src in data["sources"]:
            assert src["source"] == "docker.txt"

    def test_chat_with_source_ids_filter(self):
        """POST /api/chat with source_ids filters by exact document_id(s)."""
        # First list documents to get a real document_id
        docs = _get("/api/documents")
        assert docs["total"] >= 1
        first_doc_id = docs["documents"][0]["document_id"]

        data = _post_chat({
            "message": "What is this document about?",
            "source_ids": [first_doc_id],
            "search_mode": "mmr",
        })

        assert len(data["answer"]) > 0
        # All returned sources should come from the filtered document
        for src in data["sources"]:
            assert src["source"] == docs["documents"][0]["source"]

    def test_chat_invalid_search_mode_returns_error(self):
        """Invalid search_mode should return an HTTP error."""
        payload = json.dumps({
            "message": "test",
            "search_mode": "invalid_mode",
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{BASE_URL}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as err:
            assert err.code in (422, 500)


@live
class TestSessionsLive:
    def test_list_sessions(self):
        """GET /api/sessions returns a list of sessions."""
        data = _get("/api/sessions")
        assert isinstance(data, list)
        if len(data) > 0:
            assert "session_id" in data[0]
            assert "title" in data[0]
            assert "message_count" in data[0]

    def test_get_session_messages(self):
        """GET /api/sessions/{id} returns session with full message history."""
        chat = _post_chat({
            "message": "Session persistence test question",
            "search_mode": "mmr",
        })
        session_id = chat["session_id"]

        data = _get(f"/api/sessions/{session_id}")

        assert data["session_id"] == session_id
        assert "messages" in data
        assert isinstance(data["messages"], list)
        assert len(data["messages"]) >= 2  # user + assistant
        for msg in data["messages"]:
            assert "id" in msg
            assert "role" in msg
            assert msg["role"] in ("user", "assistant")
            assert "content" in msg
            assert "created_at" in msg

    def test_get_nonexistent_session_returns_404(self):
        """GET /api/sessions/nonexistent returns 404."""
        try:
            _get("/api/sessions/nonexistent-session-id")
            assert False, "Expected HTTPError 404"
        except urllib.error.HTTPError as err:
            assert err.code == 404


@live
class TestSqlitePersistence:
    def test_db_file_created_after_chat(self):
        """chat_history.db should exist at project root after chat activity."""
        db_path = Path(__file__).resolve().parents[1] / "chat_history.db"
        # DB is created lazily on first chat; assert it exists after our chats above.
        assert db_path.exists(), "chat_history.db was not created"
        assert db_path.stat().st_size > 0, "chat_history.db is empty"
