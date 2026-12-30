import asyncio
from types import SimpleNamespace

from src.rag import GenerationUsage, RAGApplication, strip_thinking_tags


def test_strip_thinking_tags_removes_think_and_thinking_blocks():
    response = (
        "<think>Private reasoning.</think>"
        "<thinking>More private reasoning.</thinking>"
        "The answer."
    )

    assert strip_thinking_tags(response) == "The answer."


def test_streaming_answer_does_not_leak_tags_split_across_chunks():
    class FakeLLM:
        async def astream(self, _prompt):
            for content in (
                "<thi",
                "nk>Private reasoning.</th",
                "ink>Visible ",
                "answer.",
            ):
                yield SimpleNamespace(content=content, usage_metadata=None)

    rag = RAGApplication.__new__(RAGApplication)
    rag.llm = FakeLLM()
    documents = [SimpleNamespace(page_content="Relevant context.", metadata={})]

    async def collect():
        return [
            item
            async for item in rag.generate_answer_stream(
                "Question",
                documents,
            )
        ]

    items = asyncio.run(collect())
    answer = "".join(item for item in items if isinstance(item, str))

    assert answer == "Visible answer."
    assert isinstance(items[-1], GenerationUsage)


def test_unclosed_thinking_block_is_not_exposed():
    assert strip_thinking_tags("Answer <think>private reasoning") == "Answer"
