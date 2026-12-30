import asyncio
from types import SimpleNamespace

from backend.app.api import chat as chat_api
from backend.app.api.chat import _sse_data_event
from backend.app.schemas.chat import ChatRequest


def test_sse_data_event_preserves_newlines_in_answer_tokens():
    event = _sse_data_event("First line\n\nSecond line")

    assert event == 'data: "First line\\n\\nSecond line"\n\n'


def test_chat_request_normalizes_string_null_session_id():
    request = ChatRequest(message="Test", session_id=" null ")

    assert request.session_id is None


def test_sse_error_event_uses_a_distinct_error_event():
    event = chat_api._sse_error_event("Generation failed.")

    assert event == 'event: error\ndata: {"message": "Generation failed."}\n\n'


def test_stream_generation_failure_does_not_emit_a_completion():
    class FailingMemory:
        def get_session(self, *_args):
            return None

        def create_session(self, *_args, **_kwargs):
            return None

        def add_message(self, *_args, **_kwargs):
            return "user-message"

        def get_llm_config(self, *_args, **_kwargs):
            raise RuntimeError("LLM configuration unavailable")

    app_request = SimpleNamespace(
        state=SimpleNamespace(current_user={"user_id": "test-user"}),
        app=SimpleNamespace(state=SimpleNamespace(secret_key="test-secret")),
    )

    async def collect_events():
        return [
            event
            async for event in chat_api._sse_event_stream(
                rag_service=object(),
                memory=FailingMemory(),
                request=ChatRequest(message="Test"),
                app_request=app_request,
                source_ids=[],
            )
        ]

    events = asyncio.run(collect_events())

    assert events == [
        chat_api._sse_error_event("LLM configuration unavailable")
    ]


def test_chat_stream_response_disables_proxy_buffering(monkeypatch):
    async def no_op(*_args, **_kwargs):
        return None

    async def no_sources(*_args, **_kwargs):
        return []

    monkeypatch.setattr(chat_api, "_authorized_source_ids", no_sources)
    monkeypatch.setattr(chat_api, "_validate_reply_target", no_op)
    monkeypatch.setattr(chat_api, "_validate_edit_targets", no_op)
    monkeypatch.setattr(chat_api, "_ensure_history_capacity", no_op)

    app = SimpleNamespace(
        state=SimpleNamespace(chat_memory=object(), rag_service=object())
    )
    request = SimpleNamespace(
        app=app,
        state=SimpleNamespace(current_user={"user_id": "test-user"}),
    )
    response = asyncio.run(
        chat_api.chat_stream(ChatRequest(message="Test"), request)
    )

    assert response.headers["cache-control"] == "no-cache, no-transform"
    assert response.headers["x-accel-buffering"] == "no"
