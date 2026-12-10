
"""
RAGAS evaluator configuration.

Uses:
- Ollama for local LLM evaluation
- Qwen3:8b as the evaluator model
- BGE-small-en-v1.5 for local embeddings

No cloud API key is required.
"""

from openai import OpenAI
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings


# --------------------------------------------------
# Configuration
# --------------------------------------------------

OLLAMA_BASE_URL = "http://localhost:11434/v1"

EVALUATOR_MODEL = "qwen3:8b"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


# --------------------------------------------------
# Local Ollama LLM
# --------------------------------------------------

def get_evaluator_llm():
    """
    Initialize Qwen3 through Ollama's OpenAI-compatible API.

    reasoning_effort='none' disables reasoning output
    to reduce token consumption during structured evaluation.
    """

    client = OpenAI(
        api_key="ollama",
        base_url=OLLAMA_BASE_URL,
    )

    llm = llm_factory(
        model=EVALUATOR_MODEL,
        provider="openai",
        client=client,
        temperature=0,
        max_tokens=4096,
        reasoning_effort="none",
    )

    return llm


# --------------------------------------------------
# Local Hugging Face Embeddings
# --------------------------------------------------

def get_evaluator_embeddings():
    return HuggingFaceEmbeddings(
        model="BAAI/bge-small-en-v1.5",
    )

# --------------------------------------------------
# Evaluator initialization
# --------------------------------------------------

def get_ragas_evaluator():
    """
    Initialize and return both evaluator components.
    """

    llm = get_evaluator_llm()
    embeddings = get_evaluator_embeddings()

    return llm, embeddings