
"""
RAGAS evaluator configuration.

Uses:
- vLLM for local LLM evaluation (OpenAI-compatible API)
- Qwen3-8B as the evaluator model
- BGE-small-en-v1.5 for local embeddings

No cloud API key is required.
"""
import os
from openai import OpenAI
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings


# --------------------------------------------------
# Configuration
# --------------------------------------------------

VLLM_BASE_URL = os.getenv(
    "VLLM_BASE_URL",
    "http://127.0.0.1:8000"
)

EVALUATOR_MODEL = os.getenv(
    "EVALUATOR_MODEL",
    "Qwen/Qwen3-8B"
)
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-m3"
)


# --------------------------------------------------
# vLLM LLM (OpenAI-compatible API)
# --------------------------------------------------

def get_evaluator_llm():
    """
    Initialize Qwen3-8B through vLLM's OpenAI-compatible API.

    temperature=0 for deterministic evaluation output.
    """

    client = OpenAI(
        api_key="dummy",
        base_url=f"{VLLM_BASE_URL}/v1",
    )

    llm = llm_factory(
        model=EVALUATOR_MODEL,
        provider="openai",
        client=client,
        temperature=0,
        max_tokens=4096,
    )

    return llm


# --------------------------------------------------
# Local Hugging Face Embeddings
# --------------------------------------------------

def get_evaluator_embeddings():
    return HuggingFaceEmbeddings(
        model="BAAI/bge-m3",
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
