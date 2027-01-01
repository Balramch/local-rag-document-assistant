import time

from starlette.concurrency import run_in_threadpool

from backend.app.services.rag_agent import run_agent


def estimate_tokens(text: str | None) -> int:
    """Rough token estimate: ~4 characters per token for English text."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class RAGService:
    def __init__(self, rag_application):
        self.rag = rag_application

    def ask(
        self,
        question: str,
        source: str | None = None,
        source_ids: list[str] | None = None,
        search_mode: str = "mmr",
        agent_mode: bool = False,
        document_language: str | None = None,
        user_llm_config: dict | None = None,
    ):
        if agent_mode:
            # Agent mode is handled via the streaming endpoint
            # which calls run_agent directly with the FastAPI app.
            raise ValueError("Use ask_stream_agent() for agent_mode requests.")

        # Execute the existing RAG pipeline
        answer, documents, latency_info = self.rag.ask(
            question=question,
            source=source,
            source_ids=source_ids,
            search_mode=search_mode,
            document_language=document_language,
            user_llm_config=user_llm_config,
        )

        # Ollama does not provide usage metadata for this non-streaming path.
        if latency_info is not None:
            input_text = "\n".join(
                [
                    question,
                    *(document.page_content for document in documents),
                ]
            )
            latency_info["input_tokens"] = estimate_tokens(input_text)
            latency_info["output_tokens"] = estimate_tokens(answer)
            latency_info["total_tokens"] = (
                latency_info["input_tokens"] + latency_info["output_tokens"]
            )
            latency_info["tokens_estimated"] = True

        # Convert LangChain Documents into API-friendly dictionaries
        sources = []

        for document in documents:
            metadata = document.metadata or {}

            sources.append(
                {
                    "source": metadata.get("source", "Unknown"),
                    "page": metadata.get("page"),
                    "content": document.page_content[:1000],
                }
            )

        return answer, sources, latency_info

    async def ask_stream(
        self,
        question: str,
        source: str | None = None,
        source_ids: list[str] | None = None,
        search_mode: str = "mmr",
        agent_mode: bool = False,
        document_language: str | None = None,
        user_llm_config: dict | None = None,
        app=None,
    ):
        """
        Stream the RAG pipeline token-by-token.

        Yields (token, sources, trace, latency_info) tuples.
        """

        if agent_mode:
            start_time = time.perf_counter()

            # Agent mode: run the full graph, then stream the answer.
            # run_agent is blocking (LangGraph invoke), so run it in a
            # threadpool to avoid blocking the event loop while streaming.
            answer, sources, trace = await run_in_threadpool(
                run_agent,
                app=app,
                question=question,
                source=source,
                source_ids=source_ids,
                search_mode=search_mode,
                document_language=document_language,
                agent_mode=True,
                user_llm_config=user_llm_config,
            )
            total_ms = round((time.perf_counter() - start_time) * 1000, 1)

            # Stream the answer word by word for UI effect
            words = answer.split()
            for i, word in enumerate(words):
                token = word + (" " if i < len(words) - 1 else "")
                yield token, sources, trace, None

            input_text = "\n".join(
                [question, *(source.get("content", "") for source in sources)]
            )
            input_tokens = estimate_tokens(input_text)
            output_tokens = estimate_tokens(answer)
            yield (
                "",
                sources,
                trace,
                {
                    "total_ms": total_ms,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                    "tokens_estimated": True,
                },
            )
            return

        # Non-agent mode: use the streaming RAG pipeline
        streamed_answer = ""
        async for item, documents, latency_info in self.rag.stream_ask(
            question=question,
            source=source,
            source_ids=source_ids,
            search_mode=search_mode,
            document_language=document_language,
            user_llm_config=user_llm_config,
        ):
            sources = []

            for document in documents:
                metadata = document.metadata or {}

                sources.append(
                    {
                        "source": metadata.get("source", "Unknown"),
                        "page": metadata.get("page"),
                        "content": document.page_content[:1000],
                    }
                )

            # Add token counts (input = question, output = accumulated answer so far)
            if latency_info is not None:
                estimated = False
                if latency_info.get("input_tokens") is None:
                    input_text = "\n".join(
                        [
                            question,
                            *(source.get("content", "") for source in sources),
                        ]
                    )
                    latency_info["input_tokens"] = estimate_tokens(input_text)
                    estimated = True
                if latency_info.get("output_tokens") is None:
                    latency_info["output_tokens"] = estimate_tokens(streamed_answer)
                    estimated = True
                latency_info["total_tokens"] = (
                    latency_info["input_tokens"] + latency_info["output_tokens"]
                )
                latency_info["tokens_estimated"] = estimated
            elif item:
                streamed_answer += item

            yield item, sources, [], latency_info
