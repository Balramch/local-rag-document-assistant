import asyncio
import hashlib
import json
import logging
from datetime import datetime
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from backend.app.cache import ResponseCache
from backend.app.chat_limits import (
    CHAT_HISTORY_LIMIT_MESSAGE,
    get_history_limit_error,
    get_history_limit_status,
)
from backend.app.document_access import get_owned_document_ids
from backend.app.memory import ChatMemory
from backend.app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    DeleteResponse,
    Message,
    MessageEditRequest,
    MetricsResponse,
    SessionListItem,
    SessionWithMessages,
)
from backend.app.services.evaluation_service import evaluate_message
from src.ragas_judge import compute_cache_key as compute_cache_key_func
from src.ragas_judge import (
    judge_context_precision,
    judge_context_recall,
)

router = APIRouter(prefix="/api", tags=["Chat"])

chat_history = {}  # Kept for backward compatibility during transition
logger = logging.getLogger(__name__)
CUSTOM_MODEL_PREFIX = "custom:"


def _get_response_cache(app_request: Request) -> ResponseCache | None:
    """Return the in-memory response cache, or None if disabled."""
    return getattr(app_request.app.state, "response_cache", None)


def _build_cache_key_payload(
    *,
    message: str,
    source: str | None,
    source_ids: list[str] | None,
    search_mode: str,
    agent_mode: bool,
    document_language: str | None,
    user_llm_config: dict | None,
) -> dict:
    """Build a deterministic cache key payload from all params that affect the answer."""
    return {
        "message": message,
        "source": source,
        "source_ids": sorted(source_ids or []),
        "search_mode": search_mode,
        "agent_mode": agent_mode,
        "document_language": document_language,
        "llm_config": user_llm_config,
    }


def _sse_data_event(data: str) -> str:
    return f"data: {json.dumps(data)}\n\n"


def _sse_event_event(event_type: str, data: dict | str) -> str:
    payload = data if isinstance(data, str) else json.dumps(data)
    return f"event: {event_type}\ndata: {payload}\n\n"


def _sse_error_event(message: str) -> str:
    return f"event: error\ndata: {json.dumps({'message': message})}\n\n"


def _get_memory(request: Request) -> ChatMemory:
    memory = request.app.state.chat_memory
    if memory is None:
        raise HTTPException(
            status_code=503, detail="Chat memory store is not initialized."
        )
    return memory


def _selected_llm_config(
    memory, request: ChatRequest, owner_user_id: str, secret_key: str
):
    if request.model and request.model.startswith(CUSTOM_MODEL_PREFIX):
        config_id = request.model[len(CUSTOM_MODEL_PREFIX) :]
        config = memory.get_llm_profile(
            owner_user_id,
            config_id,
            secret_key=secret_key,
        )
        if config is None:
            raise HTTPException(
                status_code=400,
                detail="The selected custom model is no longer configured.",
            )
        return config

    if request.model is None:
        return memory.get_llm_config(owner_user_id, secret_key=secret_key)
    return None


async def _validate_reply_target(memory, request: ChatRequest, owner_user_id: str):
    if request.reply_to is None:
        return
    if request.session_id is None:
        raise HTTPException(
            status_code=400,
            detail="A reply target requires an existing chat session.",
        )

    exists = await run_in_threadpool(
        memory.message_exists,
        request.session_id,
        request.reply_to,
        owner_user_id,
    )
    if not exists:
        raise HTTPException(
            status_code=404,
            detail="Reply target not found in this conversation.",
        )


async def _validate_edit_targets(
    memory: ChatMemory,
    request: ChatRequest,
    owner_user_id: str,
):
    edit_message_id = request.edit_message_id
    replace_assistant_message_id = request.replace_assistant_message_id
    if edit_message_id is None and replace_assistant_message_id is None:
        return
    if (
        edit_message_id is None
        or replace_assistant_message_id is None
        or request.session_id is None
    ):
        raise HTTPException(
            status_code=400,
            detail="Regenerating an edited message requires both message IDs and a session.",
        )

    messages = await run_in_threadpool(
        memory.get_messages,
        request.session_id,
        owner_user_id,
    )
    user_index = next(
        (
            index
            for index, message in enumerate(messages)
            if message["id"] == edit_message_id
        ),
        None,
    )
    if user_index is None or user_index + 1 >= len(messages):
        raise HTTPException(
            status_code=404,
            detail="Edited question and answer were not found in this conversation.",
        )

    user_message = messages[user_index]
    assistant_message = messages[user_index + 1]
    if (
        user_message["role"] != "user"
        or user_message["content"] != request.message
        or assistant_message["id"] != replace_assistant_message_id
        or assistant_message["role"] != "assistant"
    ):
        raise HTTPException(
            status_code=404,
            detail="Edited question and answer were not found in this conversation.",
        )


async def _ensure_history_capacity(
    memory: ChatMemory,
    session_id: str | None,
    owner_user_id: str,
    incoming_message: str,
    *,
    adds_turn: bool = True,
) -> list[dict]:
    messages = (
        await run_in_threadpool(memory.get_messages, session_id, owner_user_id)
        if session_id is not None
        else []
    )
    limit_error = get_history_limit_error(
        messages,
        incoming_message,
        adds_turn=adds_turn,
    )
    if limit_error:
        raise HTTPException(status_code=409, detail=limit_error)
    return messages


async def _authorized_source_ids(
    memory: ChatMemory,
    request: ChatRequest,
    app_request: Request,
    owner_user_id: str,
) -> list[str]:
    ingestion = getattr(app_request.app.state, "ingestion", None)
    if ingestion is None:
        raise HTTPException(
            status_code=503,
            detail="Document ingestion service not initialized. Please wait and try again.",
        )
    owned_ids = await get_owned_document_ids(
        ingestion,
        memory,
        owner_user_id,
    )
    if request.source_ids is None:
        return owned_ids

    owned_id_set = set(owned_ids)
    if any(document_id not in owned_id_set for document_id in request.source_ids):
        raise HTTPException(
            status_code=403,
            detail="One or more selected documents are not available.",
        )
    return request.source_ids


async def _sse_event_stream(
    rag_service,
    memory,
    request: ChatRequest,
    app_request: Request,
    source_ids: list[str],
):

    session_id = request.session_id or str(uuid4())
    owner_user_id = app_request.state.current_user["user_id"]

    existing = await run_in_threadpool(memory.get_session, session_id, owner_user_id)
    if existing is None:
        await run_in_threadpool(
            memory.create_session,
            session_id,
            title="New conversation",
            owner_user_id=owner_user_id,
        )

    user_message_id = request.edit_message_id
    if user_message_id is None:
        user_message_id = await run_in_threadpool(
            memory.add_message,
            session_id,
            "user",
            request.message,
            reply_to=request.reply_to,
            document_language=request.document_language,
        )

    full_answer = ""
    final_sources = []
    final_trace = []
    final_latency = None
    sources_emitted = False

    try:
        user_llm_config = _selected_llm_config(
            memory,
            request,
            owner_user_id,
            app_request.app.state.secret_key,
        )

        # --- In-memory response cache (replaces Redis) ---
        cache = _get_response_cache(app_request)
        cache_payload = _build_cache_key_payload(
            message=request.message,
            source=request.source,
            source_ids=source_ids,
            search_mode=request.search_mode,
            agent_mode=request.agent_mode,
            document_language=request.document_language,
            user_llm_config=user_llm_config,
        )
        cached = None
        if cache is not None:
            cached = cache.get(cache_payload)

        # Notify the UI that generation has started.
        yield _sse_event_event(
            "started",
            {
                "session_id": session_id,
                "user_message_id": user_message_id,
                "message": request.message,
            },
        )

        if cached is not None:
            # Cache hit: stream the stored answer without calling the LLM.
            answer, sources, latency_info = cached
            full_answer = answer
            final_sources = sources
            final_trace = []
            final_latency = latency_info
            if sources:
                yield _sse_event_event(
                    "sources",
                    {
                        "sources": sources,
                        "trace": [],
                    },
                )
            # Stream the cached answer word-by-word so the UI behaves
            # identically to a fresh generation.
            words = answer.split()
            for i, word in enumerate(words):
                token = word + (" " if i < len(words) - 1 else "")
                yield _sse_data_event(token)
        else:
            async for token, sources, trace, latency_info in rag_service.ask_stream(
                question=request.message,
                source=request.source,
                source_ids=source_ids,
                search_mode=request.search_mode,
                agent_mode=request.agent_mode,
                document_language=request.document_language,
                app=app_request.app,
                user_llm_config=user_llm_config,
                use_query_expansion=request.use_query_expansion,
            ):
                if latency_info is not None:
                    final_latency = latency_info
                    # A usage-metadata chunk can still carry a final content token
                    # (e.g. the last chunk from a streaming LLM provider). Only
                    # skip the chunk when there is no token to deliver; otherwise
                    # the final token would be silently dropped from the streamed
                    # answer and from the persisted chat history.
                    if not token:
                        continue

                # Emit sources once when the first token arrives so the UI can
                # show retrieved documents before the answer streams in.
                if sources and not sources_emitted:
                    final_sources = sources
                    final_trace = trace
                    sources_emitted = True
                    yield _sse_event_event(
                        "sources",
                        {
                            "sources": sources,
                            "trace": trace,
                        },
                    )

                full_answer += token
                final_sources = sources
                final_trace = trace

                yield _sse_data_event(token)

            # Store the freshly generated response in the in-memory cache.
            if cache is not None:
                cache.set(cache_payload, full_answer, final_sources, final_latency)

    except Exception as error:
        logger.exception("Chat stream generation failed")
        yield _sse_error_event(str(error))
        return

    assistant_message_id = request.replace_assistant_message_id
    if assistant_message_id is None:
        assistant_message_id = await run_in_threadpool(
            memory.add_message,
            session_id,
            "assistant",
            full_answer,
        )
    else:
        await run_in_threadpool(
            memory.update_assistant_message_content,
            session_id,
            assistant_message_id,
            full_answer,
            owner_user_id,
        )

    # Save evaluation data for background task
    contexts = [s["content"] for s in final_sources]
    sources = [s.get("source", "unknown") for s in final_sources]
    folder_id = final_sources[0].get("folder_id") if final_sources else None
    eval_context = {
        "question": request.message,
        "response": full_answer,
        "contexts": contexts,
        "sources": sources,
        "folder_id": folder_id,
        "latency_info": final_latency,
        "final_latency": (final_latency.get("total_ms") if final_latency else None),
    }
    if final_latency is not None:
        await run_in_threadpool(
            memory.save_token_usage,
            assistant_message_id,
            final_latency.get("total_ms"),
            final_latency.get("input_tokens"),
            final_latency.get("output_tokens"),
            final_latency.get("tokens_estimated"),
        )

    # Update session title on first exchange if still default
    existing_after = await run_in_threadpool(
        memory.get_session, session_id, owner_user_id
    )
    if existing_after is not None and existing_after["title"] == "New conversation":
        await run_in_threadpool(
            memory.update_session_title,
            session_id,
            request.message[:64],
            owner_user_id,
        )

    history_messages = await run_in_threadpool(
        memory.get_messages,
        session_id,
        owner_user_id,
    )
    history_limit = get_history_limit_status(history_messages)

    # Send complete event immediately WITHOUT evaluation data
    # (evaluation runs in background so UI stays fast)
    final_event = {
        "session_id": session_id,
        "user_message_id": user_message_id,
        "assistant_message_id": assistant_message_id,
        "sources": final_sources,
        "trace": final_trace,
        "latency": final_latency,
        "done": True,
        "evaluation": None,
        **history_limit,
    }

    # Run evaluation in background (non-blocking for UI)
    async def _bg_evaluate():
        try:
            # Compute cache key from question + contexts
            cache_key = compute_cache_key_func(
                question=eval_context["question"],
                retrieved_chunks=eval_context["contexts"],
            )

            # Check cache first
            cached = await run_in_threadpool(memory.get_cached_evaluation, cache_key)

            if cached is not None:
                # Use cached results
                evaluation_scores = {
                    "faithfulness": cached.get("faithfulness"),
                    "answer_relevancy": cached.get("answer_relevancy"),
                    "context_precision": cached.get("context_precision"),
                    "context_recall": cached.get("context_recall"),
                }
                context_precision_llm = cached.get("context_precision_llm")
                context_recall_llm = cached.get("context_recall_llm")
                print(f"[DEBUG] Cache HIT for {cache_key[:12]}...")
            else:
                # Compute fresh evaluations (all blocking Ollama calls in threadpool)
                evaluation_scores = await run_in_threadpool(
                    evaluate_message,
                    question=eval_context["question"],
                    response=eval_context["response"],
                    contexts=eval_context["contexts"],
                )
                context_precision_llm = await run_in_threadpool(
                    judge_context_precision,
                    question=eval_context["question"],
                    retrieved_chunks=eval_context["contexts"],
                )
                context_recall_llm = await run_in_threadpool(
                    judge_context_recall,
                    question=eval_context["question"],
                    retrieved_chunks=eval_context["contexts"],
                )
                print(f"[DEBUG] Cache MISS for {cache_key[:12]}... computed fresh")

            # Extract primary source (first source document name) and folder
            source = eval_context["sources"][0] if eval_context["sources"] else None
            folder_id = eval_context.get("folder_id")

            await run_in_threadpool(
                memory.save_evaluation,
                assistant_message_id,
                evaluation_scores.get("faithfulness"),
                evaluation_scores.get("answer_relevancy"),
                evaluation_scores.get("context_precision"),
                evaluation_scores.get("context_recall"),
                context_precision_llm,
                context_recall_llm,
                eval_context["final_latency"],
                (
                    eval_context["latency_info"].get("input_tokens")
                    if eval_context["latency_info"]
                    else None
                ),
                (
                    eval_context["latency_info"].get("output_tokens")
                    if eval_context["latency_info"]
                    else None
                ),
                source,
                folder_id,
                (
                    eval_context["latency_info"].get("tokens_estimated")
                    if eval_context["latency_info"]
                    else None
                ),
            )
            # Save snapshots for trend history
            total_q = 1
            await run_in_threadpool(
                memory.save_snapshot,
                "per_message",
                "faithfulness",
                evaluation_scores.get("faithfulness"),
                total_q,
                owner_user_id,
            )
            await run_in_threadpool(
                memory.save_snapshot,
                "per_message",
                "answer_relevancy",
                evaluation_scores.get("answer_relevancy"),
                total_q,
                owner_user_id,
            )
            await run_in_threadpool(
                memory.save_snapshot,
                "per_message",
                "context_precision",
                evaluation_scores.get("context_precision"),
                total_q,
                owner_user_id,
            )
            await run_in_threadpool(
                memory.save_snapshot,
                "per_message",
                "context_recall",
                evaluation_scores.get("context_recall"),
                total_q,
                owner_user_id,
            )
            await run_in_threadpool(
                memory.save_snapshot,
                "per_message",
                "context_precision_llm",
                context_precision_llm,
                total_q,
                owner_user_id,
            )
            await run_in_threadpool(
                memory.save_snapshot,
                "per_message",
                "context_recall_llm",
                context_recall_llm,
                total_q,
                owner_user_id,
            )

            # Save to evaluation cache for future reuse
            await run_in_threadpool(
                memory.save_cached_evaluation,
                cache_key,
                hashlib.sha256(eval_context["question"].encode("utf-8")).hexdigest(),
                evaluation_scores.get("faithfulness"),
                evaluation_scores.get("answer_relevancy"),
                evaluation_scores.get("context_precision"),
                evaluation_scores.get("context_recall"),
                context_precision_llm,
                context_recall_llm,
            )
            print(
                f"[DEBUG] Background evaluation saved for message {assistant_message_id}"
            )
        except Exception as eval_error:  # noqa: BLE001
            print(f"[DEBUG] Background evaluation error: {eval_error}")

    asyncio.create_task(_bg_evaluate())
    yield f"event: complete\ndata: {json.dumps(final_event)}\n\n"


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, app_request: Request):

    rag_service = app_request.app.state.rag_service

    if rag_service is None:
        if getattr(app_request.app.state, "rag_degraded", False):
            raise HTTPException(
                status_code=503,
                detail=(
                    "RAG service is running in degraded mode: no LLM backend "
                    "(Ollama/vLLM) is configured or reachable. Document upload, "
                    "auth, and chat history still work, but chat generation is "
                    "unavailable until an LLM backend is started."
                ),
            )
        raise HTTPException(status_code=503, detail="RAG service is not initialized.")

    memory = _get_memory(app_request)
    owner_user_id = app_request.state.current_user["user_id"]
    source_ids = await _authorized_source_ids(
        memory,
        request,
        app_request,
        owner_user_id,
    )

    session_id = request.session_id or str(uuid4())
    if request.session_id is not None:
        existing = await run_in_threadpool(
            memory.get_session,
            session_id,
            owner_user_id,
        )
        if existing is None:
            raise HTTPException(status_code=404, detail="Session not found.")
    await _validate_reply_target(memory, request, owner_user_id)
    await _ensure_history_capacity(
        memory,
        session_id,
        owner_user_id,
        request.message,
    )

    existing = await run_in_threadpool(memory.get_session, session_id, owner_user_id)
    if existing is None:
        await run_in_threadpool(
            memory.create_session,
            session_id,
            title="New conversation",
            owner_user_id=owner_user_id,
        )

    user_message_id = await run_in_threadpool(
        memory.add_message,
        session_id,
        "user",
        request.message,
        reply_to=request.reply_to,
        document_language=request.document_language,
    )

    try:
        # Get user's custom LLM config if available
        user_llm_config = _selected_llm_config(
            memory,
            request,
            owner_user_id,
            app_request.app.state.secret_key,
        )

        # --- In-memory response cache (replaces Redis) ---
        cache = _get_response_cache(app_request)
        cache_payload = _build_cache_key_payload(
            message=request.message,
            source=request.source,
            source_ids=source_ids,
            search_mode=request.search_mode,
            agent_mode=request.agent_mode,
            document_language=request.document_language,
            user_llm_config=user_llm_config,
        )
        cached = None
        if cache is not None:
            cached = cache.get(cache_payload)

        if cached is not None:
            answer, sources, latency_info = cached
        else:
            answer, sources, latency_info = rag_service.ask(
                question=request.message,
                source=request.source,
                source_ids=source_ids,
                search_mode=request.search_mode,
                agent_mode=request.agent_mode,
                document_language=request.document_language,
                user_llm_config=user_llm_config,
                use_query_expansion=request.use_query_expansion,
            )
            if cache is not None:
                cache.set(cache_payload, answer, sources, latency_info)
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"RAG execution failed: {error}"
        ) from error

    assistant_message_id = await run_in_threadpool(
        memory.add_message,
        session_id,
        "assistant",
        answer,
    )

    # Save evaluation context for background task
    contexts = [s["content"] for s in sources]
    source_list = [s.get("source", "unknown") for s in sources]
    folder_id = sources[0].get("folder_id") if sources else None
    eval_context = {
        "question": request.message,
        "response": answer,
        "contexts": contexts,
        "sources": source_list,
        "folder_id": folder_id,
        "latency_info": latency_info,
        "final_latency": latency_info.get("total_ms") if latency_info else None,
    }

    # Update session title on first exchange if still default
    existing_after = await run_in_threadpool(
        memory.get_session, session_id, owner_user_id
    )
    if existing_after is not None and existing_after["title"] == "New conversation":
        await run_in_threadpool(
            memory.update_session_title,
            session_id,
            request.message[:64],
            owner_user_id,
        )

    # Run evaluation in background (non-blocking for UI)
    async def _bg_evaluate():
        try:
            # Compute cache key from question + contexts
            cache_key = compute_cache_key_func(
                question=eval_context["question"],
                retrieved_chunks=eval_context["contexts"],
            )

            # Check cache first
            cached = await run_in_threadpool(memory.get_cached_evaluation, cache_key)

            if cached is not None:
                # Use cached results
                evaluation_scores = {
                    "faithfulness": cached.get("faithfulness"),
                    "answer_relevancy": cached.get("answer_relevancy"),
                    "context_precision": cached.get("context_precision"),
                    "context_recall": cached.get("context_recall"),
                }
                context_precision_llm = cached.get("context_precision_llm")
                context_recall_llm = cached.get("context_recall_llm")
                print(f"[DEBUG] Cache HIT for {cache_key[:12]}...")
            else:
                # Compute fresh evaluations (all blocking Ollama calls in threadpool)
                evaluation_scores = await run_in_threadpool(
                    evaluate_message,
                    question=eval_context["question"],
                    response=eval_context["response"],
                    contexts=eval_context["contexts"],
                )
                context_precision_llm = await run_in_threadpool(
                    judge_context_precision,
                    question=eval_context["question"],
                    retrieved_chunks=eval_context["contexts"],
                )
                context_recall_llm = await run_in_threadpool(
                    judge_context_recall,
                    question=eval_context["question"],
                    retrieved_chunks=eval_context["contexts"],
                )
                print(f"[DEBUG] Cache MISS for {cache_key[:12]}... computed fresh")

            # Extract primary source (first source document name) and folder
            source = eval_context["sources"][0] if eval_context["sources"] else None
            folder_id = eval_context.get("folder_id")

            await run_in_threadpool(
                memory.save_evaluation,
                assistant_message_id,
                evaluation_scores.get("faithfulness"),
                evaluation_scores.get("answer_relevancy"),
                evaluation_scores.get("context_precision"),
                evaluation_scores.get("context_recall"),
                context_precision_llm,
                context_recall_llm,
                eval_context["final_latency"],
                (
                    eval_context["latency_info"].get("input_tokens")
                    if eval_context["latency_info"]
                    else None
                ),
                (
                    eval_context["latency_info"].get("output_tokens")
                    if eval_context["latency_info"]
                    else None
                ),
                source,
                folder_id,
                (
                    eval_context["latency_info"].get("tokens_estimated")
                    if eval_context["latency_info"]
                    else None
                ),
            )
            # Save snapshots for trend history
            total_q = 1
            await run_in_threadpool(
                memory.save_snapshot,
                "per_message",
                "faithfulness",
                evaluation_scores.get("faithfulness"),
                total_q,
                owner_user_id,
            )
            await run_in_threadpool(
                memory.save_snapshot,
                "per_message",
                "answer_relevancy",
                evaluation_scores.get("answer_relevancy"),
                total_q,
                owner_user_id,
            )
            await run_in_threadpool(
                memory.save_snapshot,
                "per_message",
                "context_precision",
                evaluation_scores.get("context_precision"),
                total_q,
                owner_user_id,
            )
            await run_in_threadpool(
                memory.save_snapshot,
                "per_message",
                "context_recall",
                evaluation_scores.get("context_recall"),
                total_q,
                owner_user_id,
            )
            await run_in_threadpool(
                memory.save_snapshot,
                "per_message",
                "context_precision_llm",
                context_precision_llm,
                total_q,
                owner_user_id,
            )
            await run_in_threadpool(
                memory.save_snapshot,
                "per_message",
                "context_recall_llm",
                context_recall_llm,
                total_q,
                owner_user_id,
            )

            # Save to evaluation cache for future reuse
            await run_in_threadpool(
                memory.save_cached_evaluation,
                cache_key,
                hashlib.sha256(eval_context["question"].encode("utf-8")).hexdigest(),
                evaluation_scores.get("faithfulness"),
                evaluation_scores.get("answer_relevancy"),
                evaluation_scores.get("context_precision"),
                evaluation_scores.get("context_recall"),
                context_precision_llm,
                context_recall_llm,
            )
            print(
                f"[DEBUG] Background evaluation saved for message {assistant_message_id}"
            )
        except Exception as eval_error:  # noqa: BLE001
            print(f"[DEBUG] Background evaluation error: {eval_error}")

    asyncio.create_task(_bg_evaluate())

    return ChatResponse(
        session_id=session_id,
        answer=answer,
        user_message_id=user_message_id,
        assistant_message_id=assistant_message_id,
        sources=sources,
        trace=[],
        latency=latency_info,
        evaluation=None,
    )


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest, app_request: Request):

    rag_service = app_request.app.state.rag_service

    if rag_service is None:
        if getattr(app_request.app.state, "rag_degraded", False):
            raise HTTPException(
                status_code=503,
                detail=(
                    "RAG service is running in degraded mode: no LLM backend "
                    "(Ollama/vLLM) is configured or reachable. Document upload, "
                    "auth, and chat history still work, but chat generation is "
                    "unavailable until an LLM backend is started."
                ),
            )
        raise HTTPException(status_code=503, detail="RAG service is not initialized.")

    memory = _get_memory(app_request)
    owner_user_id = app_request.state.current_user["user_id"]
    source_ids = await _authorized_source_ids(
        memory,
        request,
        app_request,
        owner_user_id,
    )
    if request.session_id is not None:
        existing = await run_in_threadpool(
            memory.get_session,
            request.session_id,
            owner_user_id,
        )
        if existing is None:
            raise HTTPException(status_code=404, detail="Session not found.")
    await _validate_reply_target(memory, request, owner_user_id)
    await _validate_edit_targets(memory, request, owner_user_id)
    await _ensure_history_capacity(
        memory,
        request.session_id,
        owner_user_id,
        request.message,
        adds_turn=request.edit_message_id is None,
    )

    return StreamingResponse(
        _sse_event_stream(
            rag_service,
            memory,
            request,
            app_request,
            source_ids,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics(request: Request):

    memory = _get_memory(request)
    evaluations = await run_in_threadpool(
        memory.get_all_evaluations,
        request.state.current_user["user_id"],
    )

    if not evaluations:
        return MetricsResponse(
            retrieval_metrics={}, ragas_metrics={}, total_questions=0, generated_at=None
        )

    total = len(evaluations)
    faithfulness_vals = [
        e["faithfulness"] for e in evaluations if e.get("faithfulness") is not None
    ]
    answer_relevancy_vals = [
        e["answer_relevancy"]
        for e in evaluations
        if e.get("answer_relevancy") is not None
    ]
    context_precision_vals = [
        e["context_precision"]
        for e in evaluations
        if e.get("context_precision") is not None
    ]
    context_recall_vals = [
        e["context_recall"] for e in evaluations if e.get("context_recall") is not None
    ]
    context_precision_llm_vals = [
        e["context_precision_llm"]
        for e in evaluations
        if e.get("context_precision_llm") is not None
    ]
    context_recall_llm_vals = [
        e["context_recall_llm"]
        for e in evaluations
        if e.get("context_recall_llm") is not None
    ]

    def avg(vals):
        return sum(vals) / len(vals) if vals else None

    retrieval_metrics = {
        "total_evaluated": total,
        "precision_at_k": None,
        "recall_at_k": None,
        "mrr": None,
        "hit_rate_at_k": None,
        "note": "Retrieval metrics need ground-truth chunk IDs (not available per-chat)",
    }

    ragas_metrics = {
        "faithfulness": avg(faithfulness_vals),
        "answer_relevancy": avg(answer_relevancy_vals),
        "context_precision": avg(context_precision_vals),
        "context_recall": avg(context_recall_vals),
        "context_precision_llm": avg(context_precision_llm_vals),
        "context_recall_llm": avg(context_recall_llm_vals),
        "note": "context_precision/context_recall need reference answers; _llm variants use LLM-as-judge",
    }

    latest_created = evaluations[0]["created_at"] if evaluations else None

    return MetricsResponse(
        retrieval_metrics=retrieval_metrics,
        ragas_metrics=ragas_metrics,
        total_questions=total,
        generated_at=latest_created,
    )


@router.get("/metrics/history")
async def get_metrics_history(
    request: Request, metric_name: str | None = None, limit: int = 50
):
    """Get evaluation metric snapshots for trend history."""
    memory = _get_memory(request)
    snapshots = await run_in_threadpool(
        memory.get_snapshots,
        metric_name=metric_name,
        limit=limit,
        owner_user_id=request.state.current_user["user_id"],
    )
    return {
        "snapshots": snapshots,
        "count": len(snapshots),
    }


@router.get("/metrics/by-source")
async def get_metrics_by_source(request: Request):
    """Get per-document source evaluation metrics."""
    memory = _get_memory(request)
    evaluations = await run_in_threadpool(
        memory.get_evaluations_by_source,
        request.state.current_user["user_id"],
    )
    return {
        "sources": evaluations,
        "count": len(evaluations),
    }


@router.post("/eval/run")
async def run_evaluation(background_tasks, retrieval_only: bool = False):

    import subprocess
    import sys

    cmd = [sys.executable, "scripts/eval_ci.py"]

    if retrieval_only:
        cmd.append("--retrieval-only")

    background_tasks.add_task(subprocess.run, cmd, capture_output=True, text=True)

    return {
        "message": "Evaluation started in background",
        "retrieval_only": retrieval_only,
    }


@router.post("/eval/retrieve")
async def run_retrieval_evaluation(
    background_tasks,
    k: int = 5,
    search_mode: str = "mmr",
    dataset: str | None = None,
):

    import subprocess
    import sys

    cmd = [sys.executable, "scripts/eval_retrieval.py", "--k", str(k)]

    if search_mode:
        cmd.extend(["--search-mode", search_mode])

    if dataset:
        cmd.extend(["--dataset", dataset])

    output_path = "evaluation/retrieval_eval_results.json"
    cmd.extend(["--output", output_path])

    background_tasks.add_task(subprocess.run, cmd, capture_output=True, text=True)

    return {
        "message": "Retrieval evaluation started in background",
        "k": k,
        "search_mode": search_mode,
        "dataset": dataset,
        "output_file": output_path,
    }


@router.get("/sessions", response_model=list[SessionListItem])
async def get_sessions(request: Request):

    memory = _get_memory(request)
    sessions = await run_in_threadpool(
        memory.list_sessions,
        request.state.current_user["user_id"],
    )

    return [
        SessionListItem(
            session_id=s["session_id"],
            title=s["title"],
            message_count=s["message_count"],
            created_at=datetime.fromisoformat(s["created_at"]),
            updated_at=datetime.fromisoformat(s["updated_at"]),
        )
        for s in sessions
    ]


@router.get("/sessions/{session_id}", response_model=SessionWithMessages)
async def get_session(session_id: str, request: Request):

    memory = _get_memory(request)

    owner_user_id = request.state.current_user["user_id"]
    session = await run_in_threadpool(
        memory.get_session,
        session_id,
        owner_user_id,
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    messages = await run_in_threadpool(
        memory.get_messages,
        session_id,
        owner_user_id,
    )
    history_limit = get_history_limit_status(messages)

    return SessionWithMessages(
        session_id=session["session_id"],
        title=session["title"],
        message_count=len(messages),
        created_at=datetime.fromisoformat(session["created_at"]),
        updated_at=datetime.fromisoformat(session["updated_at"]),
        **history_limit,
        messages=[
            Message(
                id=m["id"],
                role=m["role"],
                content=m["content"],
                created_at=datetime.fromisoformat(m["created_at"]),
                latency=m.get("latency"),
                evaluation=m.get("evaluation"),
                reply_to=m.get("reply_to"),
            )
            for m in messages
        ],
    )


@router.patch("/sessions/{session_id}/messages/{message_id}")
async def edit_session_message(
    session_id: str,
    message_id: str,
    body: MessageEditRequest,
    request: Request,
):
    content = body.content.strip()
    if not content:
        raise HTTPException(
            status_code=400,
            detail="Message content cannot be empty.",
        )

    memory = _get_memory(request)
    owner_user_id = request.state.current_user["user_id"]
    session = await run_in_threadpool(
        memory.get_session,
        session_id,
        owner_user_id,
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    messages = await run_in_threadpool(
        memory.get_messages,
        session_id,
        owner_user_id,
    )
    projected_messages = [
        {**message, "content": content} if message["id"] == message_id else message
        for message in messages
    ]
    if get_history_limit_status(messages)[
        "history_limit_reached"
    ] or get_history_limit_error(
        projected_messages,
        content,
        adds_turn=False,
    ):
        raise HTTPException(
            status_code=409,
            detail=CHAT_HISTORY_LIMIT_MESSAGE,
        )

    updated = await run_in_threadpool(
        memory.update_message_content,
        session_id,
        message_id,
        content,
        owner_user_id,
    )
    if not updated:
        raise HTTPException(
            status_code=404,
            detail="User message not found.",
        )

    return {"message_id": message_id, "content": content}


@router.delete("/sessions/{session_id}", response_model=DeleteResponse)
async def delete_session(session_id: str, request: Request):

    memory = _get_memory(request)

    owner_user_id = request.state.current_user["user_id"]
    session = await run_in_threadpool(
        memory.get_session,
        session_id,
        owner_user_id,
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    deleted_messages = await run_in_threadpool(
        memory.delete_session,
        session_id,
        owner_user_id,
    )

    return DeleteResponse(
        message="Session deleted successfully.",
        session_id=session_id,
        deleted_messages=deleted_messages,
    )
