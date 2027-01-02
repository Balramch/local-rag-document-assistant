from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from config import MAX_HISTORY_MESSAGES, MAX_HISTORY_TOKENS


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Question asked by the user")

    session_id: str | None = None

    reply_to: str | None = None

    edit_message_id: str | None = None

    replace_assistant_message_id: str | None = None

    source: str | None = None

    source_ids: list[str] | None = Field(
        None, description="Exact document_id(s) to filter retrieval by."
    )

    search_mode: Literal["similarity", "mmr", "hybrid"] = "mmr"

    agent_mode: bool = Field(
        False, description="Enable agentic multi-hop RAG with LangGraph."
    )

    document_language: str | None = None

    model: str | None = Field(
        None,
        description="Selected local model name or custom configuration ID.",
    )

    use_query_expansion: bool | None = Field(
        None,
        description="Enable query expansion for improved retrieval recall.",
    )

    @field_validator("session_id", mode="before")
    @classmethod
    def normalize_empty_session_id(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip().lower() == "null":
            return None
        return value


class MessageEditRequest(BaseModel):
    content: str = Field(..., min_length=1)


class SourceDocument(BaseModel):
    source: str
    page: int | str | None = None
    content: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    user_message_id: str | None = None
    assistant_message_id: str | None = None
    sources: list[SourceDocument] = Field(default_factory=list)
    trace: list[dict] = Field(
        default_factory=list,
        description="Agent execution trace (when agent_mode is enabled).",
    )
    latency: LatencyInfo | None = Field(
        None,
        description="Per-stage latency breakdown (retrieve/rerank/generate/total ms).",
    )
    evaluation: EvaluationScore | None = Field(
        None, description="Per-message Ragas evaluation scores."
    )


class LatencyInfo(BaseModel):
    retrieve_ms: float | None = None
    rerank_ms: float | None = None
    generate_ms: float | None = None
    total_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    tokens_estimated: bool | None = None


class EvaluationScore(BaseModel):
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    context_precision_llm: float | None = None
    context_recall_llm: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    tokens_estimated: bool | None = None


# --------------------------------------------------
# Metrics / Evaluation schemas
# --------------------------------------------------


class MetricsResponse(BaseModel):
    retrieval_metrics: dict = Field(default_factory=dict)
    ragas_metrics: dict = Field(default_factory=dict)
    total_questions: int = 0
    generated_at: str | None = None


# --------------------------------------------------
# Persistent session / message schemas
# --------------------------------------------------


class Message(BaseModel):
    id: str
    role: str
    content: str
    created_at: datetime
    reply_to: str | None = None
    latency: LatencyInfo | None = None
    evaluation: EvaluationScore | None = None


class Session(BaseModel):
    session_id: str
    title: str
    message_count: int = 0
    created_at: datetime
    updated_at: datetime


class SessionWithMessages(Session):
    messages: list[Message] = Field(default_factory=list)
    history_limit_reached: bool = False
    estimated_history_tokens: int = 0
    max_history_messages: int = MAX_HISTORY_MESSAGES
    max_history_tokens: int = MAX_HISTORY_TOKENS


class SessionListItem(BaseModel):
    session_id: str
    title: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class DeleteResponse(BaseModel):
    message: str
    session_id: str
    deleted_messages: int
