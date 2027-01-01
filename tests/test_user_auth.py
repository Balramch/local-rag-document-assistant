from __future__ import annotations

import json
import sqlite3

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.api import chat as chat_api
from backend.app.api.auth import router as auth_router
from backend.app.api.chat import router as chat_router
from backend.app.api.users import router as users_router
from backend.app.chat_limits import CHAT_HISTORY_LIMIT_MESSAGE
from backend.app.main import authenticate_api_requests
from backend.app.memory import ChatMemory
from backend.app.security import hash_password, verify_password


class _StubRAGService:
    async def ask_stream(self, **kwargs):
        yield "Follow-up response.", [], [], None
        yield "", [], [], {
            "retrieve_ms": 1.0,
            "rerank_ms": 2.0,
            "generate_ms": 3.0,
            "total_ms": 6.0,
            "input_tokens": 41,
            "output_tokens": 3,
            "total_tokens": 44,
            "tokens_estimated": False,
        }


class _StubIngestion:
    def list_documents(self):
        return []


def _client(memory: ChatMemory) -> TestClient:
    app = FastAPI()
    app.state.chat_memory = memory
    app.state.ingestion = _StubIngestion()
    app.state.rag_service = _StubRAGService()
    app.state.response_cache = None
    app.state.secret_key = "test-secret-key"
    app.middleware("http")(authenticate_api_requests)
    app.include_router(auth_router)
    app.include_router(users_router)
    app.include_router(chat_router)
    return TestClient(app)


def test_password_hashing_is_salted_and_verifiable():
    first_hash = hash_password("a-secure-test-password")
    second_hash = hash_password("a-secure-test-password")

    assert first_hash != second_hash
    assert verify_password("a-secure-test-password", first_hash)
    assert not verify_password("incorrect-password", first_hash)


def test_existing_message_table_migrates_reply_reference_column(tmp_path):
    database_path = tmp_path / "existing-chat.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

    ChatMemory(database_path)

    with sqlite3.connect(database_path) as connection:
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(messages)")
        }
    assert "reply_to" in columns


def test_streamed_reply_is_saved_and_returned_in_chat_history(tmp_path, monkeypatch):
    memory = ChatMemory(tmp_path / "reply-chat.db")
    monkeypatch.setattr(
        chat_api,
        "compute_cache_key_func",
        lambda **kwargs: "test-cache-key",
    )
    monkeypatch.setattr(
        chat_api,
        "evaluate_message",
        lambda **kwargs: {
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
            "context_recall": None,
        },
    )
    monkeypatch.setattr(chat_api, "judge_context_precision", lambda **kwargs: None)
    monkeypatch.setattr(chat_api, "judge_context_recall", lambda **kwargs: None)

    with _client(memory) as client:
        setup = client.post(
            "/api/auth/setup",
            json={
                "name": "Reply Test Admin",
                "email": "reply-admin@example.com",
                "password": "reply-admin-password-123",
            },
        )
        assert setup.status_code == 201
        owner_id = setup.json()["user"]["user_id"]
        headers = {"Authorization": f"Bearer {setup.json()['token']}"}

        memory.create_session("reply-session", owner_user_id=owner_id)
        target_message_id = memory.add_message(
            "reply-session",
            "assistant",
            "Original assistant answer.",
        )

        response = client.post(
            "/api/chat/stream",
            headers=headers,
            json={
                "message": "Please expand on that answer.",
                "session_id": "reply-session",
                "reply_to": target_message_id,
            },
        )
        assert response.status_code == 200
        complete_data = response.text.split("event: complete\ndata: ", 1)[1]
        complete = json.loads(complete_data.split("\n\n", 1)[0])
        assert complete["user_message_id"]
        assert complete["assistant_message_id"]
        assert complete["latency"]["input_tokens"] == 41
        assert complete["latency"]["output_tokens"] == 3
        assert complete["latency"]["total_tokens"] == 44

        messages = client.get(
            "/api/sessions/reply-session",
            headers=headers,
        ).json()["messages"]
        assert messages[-2]["reply_to"] == target_message_id
        assert messages[-1]["id"] == complete["assistant_message_id"]
        assert messages[-1]["latency"]["input_tokens"] == 41
        assert messages[-1]["latency"]["output_tokens"] == 3
        assert messages[-1]["latency"]["tokens_estimated"] is False


def test_editing_question_regenerates_its_answer_in_place(tmp_path, monkeypatch):
    memory = ChatMemory(tmp_path / "edit-message.db")
    monkeypatch.setattr(
        chat_api,
        "compute_cache_key_func",
        lambda **kwargs: "test-edit-cache-key",
    )
    monkeypatch.setattr(
        chat_api,
        "evaluate_message",
        lambda **kwargs: {
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
            "context_recall": None,
        },
    )
    monkeypatch.setattr(chat_api, "judge_context_precision", lambda **kwargs: None)
    monkeypatch.setattr(chat_api, "judge_context_recall", lambda **kwargs: None)

    with _client(memory) as client:
        setup = client.post(
            "/api/auth/setup",
            json={
                "name": "Edit Test Admin",
                "email": "edit-admin@example.com",
                "password": "edit-admin-password-123",
            },
        )
        assert setup.status_code == 201
        owner_id = setup.json()["user"]["user_id"]
        owner_headers = {"Authorization": f"Bearer {setup.json()['token']}"}

        other_user = client.post(
            "/api/users",
            headers=owner_headers,
            json={
                "name": "Other User",
                "email": "edit-other@example.com",
                "role": "user",
                "password": "edit-other-password-123",
            },
        )
        assert other_user.status_code == 201
        other_login = client.post(
            "/api/auth/login",
            json={
                "email": "edit-other@example.com",
                "password": "edit-other-password-123",
            },
        )
        other_headers = {
            "Authorization": f"Bearer {other_login.json()['token']}"
        }

        memory.create_session("editable-session", owner_user_id=owner_id)
        reply_target_id = memory.add_message(
            "editable-session",
            "assistant",
            "Earlier answer.",
        )
        question_id = memory.add_message(
            "editable-session",
            "user",
            "Original question.",
            reply_to=reply_target_id,
        )
        answer_id = memory.add_message(
            "editable-session",
            "assistant",
            "Existing answer remains.",
        )
        later_question_id = memory.add_message(
            "editable-session",
            "user",
            "A later question.",
        )
        later_answer_id = memory.add_message(
            "editable-session",
            "assistant",
            "A later answer.",
        )

        response = client.patch(
            f"/api/sessions/editable-session/messages/{question_id}",
            headers=owner_headers,
            json={"content": "  Edited question.  "},
        )
        assert response.status_code == 200
        assert response.json()["content"] == "Edited question."

        regeneration = client.post(
            "/api/chat/stream",
            headers=owner_headers,
            json={
                "message": "Edited question.",
                "session_id": "editable-session",
                "edit_message_id": question_id,
                "replace_assistant_message_id": answer_id,
            },
        )
        assert regeneration.status_code == 200
        complete_data = regeneration.text.split(
            "event: complete\ndata: ", 1
        )[1]
        complete = json.loads(complete_data.split("\n\n", 1)[0])
        assert complete["user_message_id"] == question_id
        assert complete["assistant_message_id"] == answer_id

        messages = client.get(
            "/api/sessions/editable-session",
            headers=owner_headers,
        ).json()["messages"]
        assert len(messages) == 5
        assert messages[1]["content"] == "Edited question."
        assert messages[1]["reply_to"] == reply_target_id
        assert messages[2]["id"] == answer_id
        assert messages[2]["content"] == "Follow-up response."
        assert messages[3]["id"] == later_question_id
        assert messages[3]["content"] == "A later question."
        assert messages[4]["id"] == later_answer_id
        assert messages[4]["content"] == "A later answer."

        assert client.patch(
            f"/api/sessions/editable-session/messages/{answer_id}",
            headers=owner_headers,
            json={"content": "Not editable."},
        ).status_code == 404
        assert client.patch(
            f"/api/sessions/editable-session/messages/{question_id}",
            headers=other_headers,
            json={"content": "Not your message."},
        ).status_code == 404
        assert client.patch(
            f"/api/sessions/editable-session/messages/{question_id}",
            headers=owner_headers,
            json={"content": "   "},
        ).status_code == 400


def test_chat_memory_limits_are_returned_and_enforced(tmp_path):
    memory = ChatMemory(tmp_path / "chat-limits.db")

    with _client(memory) as client:
        setup = client.post(
            "/api/auth/setup",
            json={
                "name": "Limit Test Admin",
                "email": "limit-admin@example.com",
                "password": "limit-admin-password-123",
            },
        )
        assert setup.status_code == 201
        owner_id = setup.json()["user"]["user_id"]
        headers = {"Authorization": f"Bearer {setup.json()['token']}"}

        memory.create_session("message-limited", owner_user_id=owner_id)
        for index in range(14):
            role = "user" if index % 2 == 0 else "assistant"
            memory.add_message(
                "message-limited",
                role,
                f"Message {index}.",
            )

        memory.create_session("token-limited", owner_user_id=owner_id)
        memory.add_message(
            "token-limited",
            "user",
            "x" * 8000,
        )

        message_limited = client.get(
            "/api/sessions/message-limited",
            headers=headers,
        )
        assert message_limited.status_code == 200
        assert message_limited.json()["history_limit_reached"] is True
        assert message_limited.json()["max_history_messages"] == 15
        assert client.post(
            "/api/chat/stream",
            headers=headers,
            json={
                "message": "One more question.",
                "session_id": "message-limited",
            },
        ).json()["detail"] == CHAT_HISTORY_LIMIT_MESSAGE

        token_limited = client.get(
            "/api/sessions/token-limited",
            headers=headers,
        )
        assert token_limited.status_code == 200
        assert token_limited.json()["history_limit_reached"] is True
        assert token_limited.json()["estimated_history_tokens"] >= 2000
        assert client.post(
            "/api/chat",
            headers=headers,
            json={
                "message": "One more question.",
                "session_id": "token-limited",
            },
        ).json()["detail"] == CHAT_HISTORY_LIMIT_MESSAGE


def test_auth_roles_private_chats_and_password_revocation(tmp_path):
    memory = ChatMemory(tmp_path / "chat.db")
    memory.create_session("legacy-session")

    with _client(memory) as client:
        assert client.get("/api/auth/setup-status").json() == {
            "setup_required": True
        }
        assert client.get("/api/users").status_code == 401
        assert client.post(
            "/api/auth/setup",
            json={
                "name": "Workspace Admin",
                "email": "admin@example.com",
                "password": "short",
            },
        ).status_code == 400

        setup = client.post(
            "/api/auth/setup",
            json={
                "name": "Workspace Admin",
                "email": "admin@example.com",
                "password": "admin-password-123",
            },
        )
        assert setup.status_code == 201
        admin = setup.json()["user"]
        admin_headers = {"Authorization": f"Bearer {setup.json()['token']}"}
        assert memory.get_session("legacy-session", admin["user_id"]) is not None
        assert (
            client.patch(
                f"/api/users/{admin['user_id']}",
                headers=admin_headers,
                json={"role": "user"},
            ).status_code
            == 400
        )
        assert (
            client.patch(
                f"/api/users/{admin['user_id']}",
                headers=admin_headers,
                json={"password": "another-admin-password-123"},
            ).status_code
            == 400
        )
        assert client.post(
            "/api/auth/setup",
            json={
                "name": "Other Admin",
                "email": "other@example.com",
                "password": "another-password-123",
            },
        ).status_code == 409

        created = client.post(
            "/api/users",
            headers=admin_headers,
            json={
                "name": "Private User",
                "email": "user@example.com",
                "role": "user",
                "password": "user-password-123",
            },
        )
        assert created.status_code == 201
        assert "password" not in created.json()["user"]
        user = created.json()["user"]

        first_login = client.post(
            "/api/auth/login",
            json={
                "email": "user@example.com",
                "password": "user-password-123",
            },
        )
        second_login = client.post(
            "/api/auth/login",
            json={
                "email": "user@example.com",
                "password": "user-password-123",
            },
        )
        assert first_login.status_code == second_login.status_code == 200
        user_headers = {
            "Authorization": f"Bearer {first_login.json()['token']}"
        }
        second_user_headers = {
            "Authorization": f"Bearer {second_login.json()['token']}"
        }
        assert client.get("/api/users", headers=user_headers).status_code == 403

        memory.create_session("admin-chat", owner_user_id=admin["user_id"])
        memory.add_message("admin-chat", "user", "admin's private question")
        memory.create_session("user-chat", owner_user_id=user["user_id"])
        memory.add_message("user-chat", "user", "user's private question")
        previous_answer_id = memory.add_message(
            "user-chat",
            "assistant",
            "The previous answer.",
        )
        memory.add_message(
            "user-chat",
            "user",
            "A question replying to that answer.",
            reply_to=previous_answer_id,
        )
        assert memory.message_exists(
            "user-chat",
            previous_answer_id,
            user["user_id"],
        )
        assert not memory.message_exists(
            "admin-chat",
            previous_answer_id,
            user["user_id"],
        )

        own_sessions = client.get("/api/sessions", headers=user_headers)
        assert own_sessions.status_code == 200
        assert [session["session_id"] for session in own_sessions.json()] == [
            "user-chat"
        ]
        session_messages = client.get(
            "/api/sessions/user-chat",
            headers=user_headers,
        ).json()["messages"]
        assert session_messages[-1]["reply_to"] == previous_answer_id
        assert (
            client.get("/api/sessions/admin-chat", headers=user_headers).status_code
            == 404
        )
        assert (
            client.get("/api/sessions/user-chat", headers=admin_headers).status_code
            == 404
        )

        password_update = client.patch(
            "/api/auth/me",
            headers=user_headers,
            json={
                "current_password": "user-password-123",
                "new_password": "new-user-password-456",
            },
        )
        assert password_update.status_code == 200
        assert client.get("/api/auth/me", headers=user_headers).status_code == 200
        assert client.get("/api/auth/me", headers=second_user_headers).status_code == 401
        assert (
            client.post(
                "/api/auth/login",
                json={
                    "email": "user@example.com",
                    "password": "user-password-123",
                },
            ).status_code
            == 401
        )

        assert client.post("/api/auth/logout", headers=user_headers).status_code == 200
        assert client.get("/api/auth/me", headers=user_headers).status_code == 401
