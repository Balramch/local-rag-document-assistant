import time

from starlette.concurrency import run_in_threadpool

from backend.app.services.rag_agent import run_agent
from config import config
from src.semantic_cache import SemanticResponseCache


def estimate_tokens(text: str | None) -> int:
    """Rough token estimate: ~4 characters per token for English text."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class RAGService:
    def __init__(self, rag_application):
        self.rag = rag_application

        # Semantic response cache — returns cached answers for similar
        # questions without calling the LLM.
        self.semantic_cache = (
            SemanticResponseCache() if config.enable_response_cache else None
        )

    # ------------------------------------------------------------------
    # Non-streaming ask
    # ------------------------------------------------------------------

    def ask(
        self,
        question: str,
        source: str | None = None,
        source_ids: list[str] | None = None,
        search_mode: str = "mmr",
        agent_mode: bool = False,
        document_language: str | None = None,
        user_llm_config: dict | None = None,
        use_query_expansion: bool | None = None,
    ):
        if agent_mode:
            # Agent mode is handled via the streaming endpoint
            # which calls run_agent directly with the FastAPI app.
            raise ValueError("Use ask_stream_agent() for agent_mode requests.")

        # --- Semantic cache lookup ---
        cached = (
            self.semantic_cache.lookup(question)
            if self.semantic_cache is not None
            else None
        )
        if cached is not None:
            sources = cached.sources or []
            latency_info = {
                "retrieve_ms": 0.0,
                "rerank_ms": 0.0,
                "generate_ms": 0.0,
                "total_ms": 0.0,
                "cache_hit": True,
                "cache_latency_ms": cached.latency_info.get("total_ms", 0)
                if cached.latency_info
                else 0,
            }
            return cached.answer, sources, latency_info

        # --- Cache miss: execute the RAG pipeline ---
        answer, documents, latency_info = self.rag.ask(
            question=question,
            source=source,
            source_ids=source_ids,
            search_mode=search_mode,
            document_language=document_language,
            user_llm_config=user_llm_config,
            use_parent_documents=True,
            use_query_expansion=use_query_expansion,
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
            latency_info["cache_hit"] = False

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

        # --- Store in semantic cache (fire-and-forget, non-blocking) ---
        if self.semantic_cache is not None:
            self.semantic_cache.store(
                question=question,
                answer=answer,
                sources=sources,
                latency_info=latency_info,
            )

        return answer, sources, latency_info

    # ------------------------------------------------------------------
    # Streaming ask
    # ------------------------------------------------------------------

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
        use_query_expansion: bool | None = None,
    ):
        """
        Stream the RAG pipeline token-by-token.

        Yields (token, sources, trace, latency_info) tuples.
        """

        # --- Semantic cache lookup ---
        cached = (
            self.semantic_cache.lookup(question)
            if self.semantic_cache is not None
            else None
        )
        if cached is not None:
            sources = cached.sources or []
            trace = []
            total_ms = (
                cached.latency_info.get("total_ms", 0) if cached.latency_info else 0
            )

            # Stream the cached answer word by word so the UI behaves
            # identically to a fresh generation.
            words = cached.answer.split()
            for i, word in enumerate(words):
                token = word + (" " if i < len(words) - 1 else "")
                yield token, sources, trace, None

            yield (
                "",
                sources,
                trace,
                {
                    "total_ms": total_ms,
                    "input_tokens": estimate_tokens(question + "\n" + cached.answer),
                    "output_tokens": estimate_tokens(cached.answer),
                    "total_tokens": estimate_tokens(question + "\n" + cached.answer),
                    "tokens_estimated": True,
                    "cache_hit": True,
                },
            )
            return

        # --- Cache miss ---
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
                    "cache_hit": False,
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
            use_parent_documents=True,
            use_query_expansion=use_query_expansion,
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
                latency_info["cache_hit"] = False
            elif item:
                streamed_answer += item

            yield item, sources, [], latency_info

        # --- Store in semantic cache (fire-and-forget) ---
        if streamed_answer and self.semantic_cache is not None:
            final_latency = latency_info if latency_info else None
            self.semantic_cache.store(
                question=question,
                answer=streamed_answer,
                sources=sources,
                latency_info=final_latency,
            )
