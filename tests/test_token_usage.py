import asyncio
from types import SimpleNamespace

from backend.app.memory import ChatMemory
from backend.app.services.rag_service import RAGService
from src.rag import GenerationUsage, RAGApplication


class FakeStreamingLLM:
    async def astream(self, _prompt):
        yield SimpleNamespace(content="Grounded ", usage_metadata=None)
        yield SimpleNamespace(
            content="answer.",
            usage_metadata={
                "input_tokens": 72,
                "output_tokens": 4,
                "total_tokens": 76,
            },
        )


def test_generation_stream_reports_model_usage_with_final_latency():
    rag = object.__new__(RAGApplication)
    rag.llm = FakeStreamingLLM()
    document = SimpleNamespace(
        page_content="Private project details.",
        metadata={"source": "project.txt"},
    )

    async def collect():
        return [
            item
            async for item in rag.generate_answer_stream(
                "Summarize this.",
                [document],
            )
        ]

    items = asyncio.run(collect())

    assert items[:2] == ["Grounded ", "answer."]
    assert isinstance(items[-1], GenerationUsage)
    assert items[-1].input_tokens == 72
    assert items[-1].output_tokens == 4
    assert items[-1].latency_ms >= 0


def test_stream_service_counts_complete_answer_when_provider_usage_missing():
    class FakeRAG:
        async def stream_ask(self, **_kwargs):
            yield "The ", [], None
            yield "full answer.", [], None
            yield "", [], {"total_ms": 14.0}

    async def collect():
        return [
            item
            async for item in RAGService(FakeRAG()).ask_stream(
                "What is this?",
            )
        ]

    streamed_items = asyncio.run(collect())
    final_usage = streamed_items[-1][3]

    assert "".join(item[0] for item in streamed_items[:-1]) == "The full answer."
    assert final_usage["output_tokens"] == 4
    assert final_usage["input_tokens"] > 0
    assert final_usage["total_tokens"] == (
        final_usage["input_tokens"] + final_usage["output_tokens"]
    )
    assert final_usage["tokens_estimated"] is True


def test_stream_service_preserves_exact_model_usage():
    class FakeRAG:
        async def stream_ask(self, **_kwargs):
            yield "Exact answer.", [], None
            yield "", [], {
                "total_ms": 14.0,
                "input_tokens": 91,
                "output_tokens": 3,
                "total_tokens": 94,
            }

    async def collect():
        return [
            item
            async for item in RAGService(FakeRAG()).ask_stream(
                "What is this?",
            )
        ]

    streamed_items = asyncio.run(collect())
    final_usage = streamed_items[-1][3]

    assert final_usage["input_tokens"] == 91
    assert final_usage["output_tokens"] == 3
    assert final_usage["total_tokens"] == 94
    assert final_usage["tokens_estimated"] is False


def test_stream_token_usage_persists_in_chat_history(tmp_path):
    memory = ChatMemory(tmp_path / "chat.db")
    owner = memory.create_first_admin(
        "Admin",
        "token-usage-admin@example.com",
        "password-hash",
    )
    memory.create_session("usage-session", owner_user_id=owner["user_id"])
    assistant_id = memory.add_message(
        "usage-session",
        "assistant",
        "A response.",
    )
    memory.save_evaluation(
        assistant_id,
        latency_ms=21.5,
        input_tokens=83,
        output_tokens=5,
        tokens_estimated=False,
    )

    message = memory.get_messages("usage-session", owner["user_id"])[0]

    assert message["latency"]["input_tokens"] == 83
    assert message["latency"]["output_tokens"] == 5
    assert message["latency"]["total_tokens"] == 88
    assert message["latency"]["tokens_estimated"] is False
