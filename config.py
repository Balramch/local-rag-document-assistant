import os
from dataclasses import dataclass, field


@dataclass
class AppConfig:
    """Application configuration, overridable via environment variables."""

    # ------------------------------------------------------------------
    # Environment
    # ------------------------------------------------------------------
    environment: str = field(default_factory=lambda: os.getenv("ENVIRONMENT", "local"))

    # ------------------------------------------------------------------
    # vLLM (OpenAI-compatible API server) — production/staging
    # ------------------------------------------------------------------
    vllm_base_url: str = field(
        default_factory=lambda: os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000")
    )
    vllm_model: str = field(
        default_factory=lambda: os.getenv("VLLM_MODEL", "Qwen/Qwen3-8B")
    )
    vllm_api_key: str = field(
        default_factory=lambda: os.getenv("VLLM_API_KEY", "dummy")
    )

    # ------------------------------------------------------------------
    # Ollama (local LLM) — local development
    # ------------------------------------------------------------------
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    )

    # ------------------------------------------------------------------
    # LLM model (used by both Ollama and vLLM backends)
    # ------------------------------------------------------------------
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "Qwen/Qwen3-8B")
    )

    # ------------------------------------------------------------------
    # LLM settings
    # ------------------------------------------------------------------
    llm_context_window: int = field(
        default_factory=lambda: int(os.getenv("LLM_CONTEXT_WINDOW", "8192"))
    )
    max_output_tokens: int = field(
        default_factory=lambda: int(os.getenv("MAX_OUTPUT_TOKENS", "1500"))
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("TEMPERATURE", "0"))
    )

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------
    @property
    def use_vllm(self) -> bool:
        """True when the environment is configured to use vLLM."""
        return self.environment in ("staging", "production")

    @property
    def use_ollama(self) -> bool:
        """True when the environment is configured to use Ollama."""
        return self.environment == "local"

    @property
    def llm_base_url(self) -> str:
        """Return the base URL for the active LLM backend."""
        if self.use_vllm:
            return self.vllm_base_url
        return self.ollama_base_url

    # ------------------------------------------------------------------
    # Embedding settings
    # ------------------------------------------------------------------
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    )
    embedding_normalize: bool = field(
        default_factory=lambda: (
            os.getenv("EMBEDDING_NORMALIZE", "true").lower() == "true"
        )
    )
    embedding_batch_size: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
    )

    # ------------------------------------------------------------------
    # Reranker settings
    # ------------------------------------------------------------------
    reranker_model: str = field(
        default_factory=lambda: os.getenv(
            "RERANKER_MODEL",
            "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        )
    )

    # ------------------------------------------------------------------
    # Retrieval settings
    # ------------------------------------------------------------------
    retrieval_top_k: int = field(
        default_factory=lambda: int(os.getenv("RETRIEVAL_TOP_K", "8"))
    )
    max_retrieval_chunks: int = field(
        default_factory=lambda: int(os.getenv("MAX_RETRIEVAL_CHUNKS", "4"))
    )
    max_retrieval_tokens: int = field(
        default_factory=lambda: int(os.getenv("MAX_RETRIEVAL_TOKENS", "3500"))
    )
    min_relevance_score: float = field(
        default_factory=lambda: float(os.getenv("MIN_RELEVANCE_SCORE", "0.20"))
    )
    mmr_fetch_k: int = field(
        default_factory=lambda: int(os.getenv("MMR_FETCH_K", "20"))
    )
    mmr_lambda: float = field(
        default_factory=lambda: float(os.getenv("MMR_LAMBDA", "0.5"))
    )

    # ------------------------------------------------------------------
    # Query Expansion
    # ------------------------------------------------------------------
    enable_query_expansion: bool = field(
        default_factory=lambda: (
            os.getenv("ENABLE_QUERY_EXPANSION", "true").lower() == "true"
        )
    )
    query_expansion_variants: int = field(
        default_factory=lambda: int(os.getenv("QUERY_EXPANSION_VARIANTS", "3"))
    )

    # ------------------------------------------------------------------
    # Hybrid Search Weights
    # ------------------------------------------------------------------
    hybrid_vector_weight: float = field(
        default_factory=lambda: float(os.getenv("HYBRID_VECTOR_WEIGHT", "0.6"))
    )
    hybrid_bm25_weight: float = field(
        default_factory=lambda: float(os.getenv("HYBRID_BM25_WEIGHT", "0.4"))
    )

    # ------------------------------------------------------------------
    # Chat / memory settings
    # ------------------------------------------------------------------
    max_history_messages: int = field(
        default_factory=lambda: int(os.getenv("MAX_HISTORY_MESSAGES", "15"))
    )
    max_history_tokens: int = field(
        default_factory=lambda: int(os.getenv("MAX_HISTORY_TOKENS", "2000"))
    )
    enable_conversation_summary: bool = field(
        default_factory=lambda: (
            os.getenv("ENABLE_CONVERSATION_SUMMARY", "true").lower() == "true"
        )
    )
    summary_trigger_messages: int = field(
        default_factory=lambda: int(os.getenv("SUMMARY_TRIGGER_MESSAGES", "20"))
    )

    # ------------------------------------------------------------------
    # Infrastructure
    # ------------------------------------------------------------------
    chroma_dir: str = field(
        default_factory=lambda: os.getenv("CHROMA_DIR", "chroma_db")
    )
    redis_url: str = field(
        default_factory=lambda: os.getenv("REDIS_URL", "redis://redis:6379/0")
    )
    upload_dir: str = field(default_factory=lambda: os.getenv("UPLOAD_DIR", "uploads"))
    data_dir: str = field(default_factory=lambda: os.getenv("DATA_DIR", "data"))

    # ------------------------------------------------------------------
    # Caching
    # ------------------------------------------------------------------
    response_cache_ttl: int = field(
        default_factory=lambda: int(os.getenv("RESPONSE_CACHE_TTL", "3600"))
    )
    enable_response_cache: bool = field(
        default_factory=lambda: (
            os.getenv("ENABLE_RESPONSE_CACHE", "false").lower() == "true"
        )
    )

    # ------------------------------------------------------------------
    # Server
    # ------------------------------------------------------------------
    host: str = field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "8001")))
    workers: int = field(default_factory=lambda: int(os.getenv("WORKERS", "1")))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "info"))

    # ------------------------------------------------------------------
    # Security / auth
    # ------------------------------------------------------------------
    session_lifetime_days: int = field(
        default_factory=lambda: int(os.getenv("SESSION_LIFETIME_DAYS", "7"))
    )
    password_iterations: int = field(
        default_factory=lambda: int(os.getenv("PASSWORD_ITERATIONS", "600000"))
    )


# Module-level singleton (loaded once at import, reloadable via reload()).
config = AppConfig()


def reload() -> AppConfig:
    """Re-read environment variables and update the module-level config.

    Returns the updated config instance.
    """
    global config
    config = AppConfig()
    return config


# Backwards-compatible module-level constants (used by existing code).
LLM_CONTEXT_WINDOW = config.llm_context_window
MAX_HISTORY_MESSAGES = config.max_history_messages
MAX_HISTORY_TOKENS = config.max_history_tokens
MAX_RETRIEVAL_CHUNKS = config.max_retrieval_chunks
MAX_RETRIEVAL_TOKENS = config.max_retrieval_tokens
MAX_OUTPUT_TOKENS = config.max_output_tokens
ENABLE_CONVERSATION_SUMMARY = config.enable_conversation_summary
SUMMARY_TRIGGER_MESSAGES = config.summary_trigger_messages
ENABLE_QUERY_EXPANSION = config.enable_query_expansion
QUERY_EXPANSION_VARIANTS = config.query_expansion_variants
HYBRID_VECTOR_WEIGHT = config.hybrid_vector_weight
HYBRID_BM25_WEIGHT = config.hybrid_bm25_weight


def estimate_tokens(text: str) -> int:
    """Estimate token usage; exact counts depend on the model tokenizer."""
    return (len(text.encode("utf-8")) + 3) // 4
