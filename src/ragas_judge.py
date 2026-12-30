
"""LLM-as-judge evaluation for independent relevance judgments.

Uses vLLM (Qwen3-8B) to judge whether retrieved chunks are relevant to
a question, independent of the retrieval system that returned them.

This provides ground truth that doesn't change when retrieval changes,
enabling true regression detection.

Includes in-memory caching to avoid re-evaluating the same question+contexts.
"""

from __future__ import annotations
import os
import hashlib
import json
import urllib.request
from urllib.error import HTTPError, URLError

VLLM_BASE_URL = os.getenv(
    "VLLM_BASE_URL",
    "http://127.0.0.1:8000"
)
JUDGE_MODEL = os.getenv(
    "JUDGE_MODEL",
    "Qwen/Qwen3-8B"
)


def compute_cache_key(
    question: str,
    retrieved_chunks: list[str],
    expected_answer: str | None = None,
) -> str:
    """Compute a deterministic cache key from question + contexts + reference."""
    hasher = hashlib.sha256()
    hasher.update(question.encode("utf-8"))
    hasher.update(b"\n---\n")
    for chunk in retrieved_chunks:
        hasher.update(chunk.encode("utf-8"))
        hasher.update(b"\n---\n")
    if expected_answer:
        hasher.update(b"REF:\n")
        hasher.update(expected_answer.encode("utf-8"))
    return hasher.hexdigest()


class RagasJudge:
    """LLM-as-judge for independent chunk relevance evaluation."""

    def __init__(self, base_url: str = VLLM_BASE_URL, model: str = JUDGE_MODEL) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        # In-memory cache: cache_key -> dict of scores
        self._cache: dict[str, dict] = {}

    def _call_vllm(self, prompt: str) -> str:
        """Call vLLM chat completions API and return response text."""
        data = json.dumps(
            {
                "model": self._model,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0,
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                result = json.loads(resp.read().decode())
        except HTTPError as error:
            body = error.read().decode() if error.fp else ""
            raise RuntimeError(
                f"vLLM returned HTTP {error.code}: {body}"
            ) from error
        except (URLError, OSError) as error:
            raise RuntimeError(
                f"Cannot connect to vLLM at {self._base_url}: {error}"
            ) from error

        choices = result.get("choices", [])
        if not choices:
            return ""
        return choices[0].get("message", {}).get("content", "")

    def judge_chunk_relevance(
        self,
        question: str,
        chunk_content: str,
        expected_answer: str | None = None,
    ) -> float:
        """Judge whether a chunk is relevant to the question.

        Returns a score from 0 to 1.
        1.0 = highly relevant, directly supports answering the question
        0.5 = partially relevant, contains some related information
        0.0 = not relevant, does not help answer the question
        """
        reference_part = ""
        if expected_answer:
            reference_part = (
                f"\nExpected Answer: {expected_answer}\n"
                "Judge whether the chunk contains information that helps "
                "support or construct the expected answer."
            )

        prompt = (
            "You are an expert relevance judge. Given a question, a retrieved "
            "context chunk, and optionally an expected answer, rate the "
            "RELEVANCE of the chunk from 0 to 1.\n\n"
            f"Question: {question}\n"
            f"Context Chunk: {chunk_content}\n"
            f"{reference_part}\n\n"
            "Score (0-1, just the number):\n"
            "  1.0 = highly relevant, directly supports answering the question\n"
            "  0.5 = partially relevant, contains some related information\n"
            "  0.0 = not relevant, does not help answer the question\n"
        )
        text = self._call_vllm(prompt)
        return self._parse_score(text)

    def judge_context_precision(
        self,
        question: str,
        retrieved_chunks: list[str],
        expected_answer: str | None = None,
    ) -> float:
        """Judge context precision with reference.

        Context precision = proportion of retrieved chunks that are relevant.
        Uses expected answer as reference for what "relevant" means.
        """
        if not retrieved_chunks:
            return 0.0

        scores = [
            self.judge_chunk_relevance(question, chunk, expected_answer)
            for chunk in retrieved_chunks
        ]
        return sum(scores) / len(scores)

    def judge_context_recall(
        self,
        question: str,
        retrieved_chunks: list[str],
        expected_answer: str | None = None,
    ) -> float:
        """Judge context recall with reference.

        Context recall = how well the retrieved chunks cover the expected answer.
        Judges whether the expected answer can be constructed from the
        retrieved chunks.
        """
        if not retrieved_chunks:
            return 0.0

        if not expected_answer:
            # Without a reference, fall back to average chunk relevance
            scores = [
                self.judge_chunk_relevance(question, chunk)
                for chunk in retrieved_chunks
            ]
            return sum(scores) / len(scores)

        context_text = "\n".join(retrieved_chunks)

        prompt = (
            "You are an expert recall judge. Given a question, an expected "
            "answer, and retrieved context chunks, rate the CONTEXT RECALL "
            "from 0 to 1. Context recall measures whether the retrieved "
            "chunks contain sufficient information to construct the "
            "expected answer.\n\n"
            f"Question: {question}\n"
            f"Expected Answer: {expected_answer}\n"
            f"Retrieved Context:\n{context_text}\n\n"
            "Score (0-1, just the number):\n"
            "  1.0 = all expected answer information is covered by context\n"
            "  0.5 = some expected answer information is covered\n"
            "  0.0 = no expected answer information is covered\n"
        )
        text = self._call_vllm(prompt)
        return self._parse_score(text)

    def evaluate_all(
        self,
        question: str,
        retrieved_chunks: list[str],
        expected_answer: str | None = None,
        cache_key: str | None = None,
        memory=None,
    ) -> dict:
        """Evaluate all metrics with optional caching.

        If cache_key is provided and found in cache (memory or SQLite),
        returns cached results without calling Ollama.
        Otherwise, computes all scores and caches them.

        Args:
            question: The user question
            retrieved_chunks: List of retrieved chunk contents
            expected_answer: Optional reference answer
            cache_key: Optional pre-computed cache key
            memory: Optional ChatMemory instance for persistent cache

        Returns:
            dict with keys: faithfulness, answer_relevancy,
            context_precision, context_recall,
            context_precision_llm, context_recall_llm
        """
        # Try cache first
        if cache_key:
            cached = self._get_from_cache(cache_key)
            if cached is None and memory is not None:
                cached = memory.get_cached_evaluation(cache_key)
                if cached is not None:
                    # Restore to memory cache
                    self._cache[cache_key] = {
                        "faithfulness": cached.get("faithfulness"),
                        "answer_relevancy": cached.get("answer_relevancy"),
                        "context_precision": cached.get("context_precision"),
                        "context_recall": cached.get("context_recall"),
                        "context_precision_llm": cached.get("context_precision_llm"),
                        "context_recall_llm": cached.get("context_recall_llm"),
                    }
            if cached is not None:
                return {
                    "faithfulness": cached.get("faithfulness"),
                    "answer_relevancy": cached.get("answer_relevancy"),
                    "context_precision": cached.get("context_precision"),
                    "context_recall": cached.get("context_recall"),
                    "context_precision_llm": cached.get("context_precision_llm"),
                    "context_recall_llm": cached.get("context_recall_llm"),
                    "cached": True,
                }

        # Compute all scores
        faithfulness = self.judge_chunk_relevance(
            question=question,
            chunk_content=retrieved_chunks[0] if retrieved_chunks else "",
            expected_answer=expected_answer,
        )
        answer_relevancy = self.judge_chunk_relevance(
            question=question,
            chunk_content=retrieved_chunks[-1] if retrieved_chunks else "",
            expected_answer=expected_answer,
        )
        context_precision = self.judge_context_precision(
            question=question,
            retrieved_chunks=retrieved_chunks,
            expected_answer=expected_answer,
        )
        context_recall = self.judge_context_recall(
            question=question,
            retrieved_chunks=retrieved_chunks,
            expected_answer=expected_answer,
        )

        results = {
            "faithfulness": faithfulness,
            "answer_relevancy": answer_relevancy,
            "context_precision": context_precision,
            "context_recall": context_recall,
            "context_precision_llm": context_precision,
            "context_recall_llm": context_recall,
            "cached": False,
        }

        # Save to cache
        if cache_key:
            self._save_to_cache(cache_key, results)
            if memory is not None:
                memory.save_cached_evaluation(
                    cache_key=cache_key,
                    question_hash=hashlib.sha256(
                        question.encode("utf-8")
                    ).hexdigest(),
                    faithfulness=faithfulness,
                    answer_relevancy=answer_relevancy,
                    context_precision=context_precision,
                    context_recall=context_recall,
                    context_precision_llm=context_precision,
                    context_recall_llm=context_recall,
                )

        return results


# Singleton instance
ragas_judge = RagasJudge()


def judge_chunk_relevance(
    question: str,
    chunk_content: str,
    expected_answer: str | None = None,
) -> float:
    """Convenience function to judge chunk relevance."""
    return ragas_judge.judge_chunk_relevance(
        question, chunk_content, expected_answer
    )


def judge_context_precision(
    question: str,
    retrieved_chunks: list[str],
    expected_answer: str | None = None,
) -> float:
    """Convenience function to judge context precision."""
    return ragas_judge.judge_context_precision(
        question, retrieved_chunks, expected_answer
    )


def judge_context_recall(
    question: str,
    retrieved_chunks: list[str],
    expected_answer: str | None = None,
) -> float:
    """Convenience function to judge context recall."""
    return ragas_judge.judge_context_recall(
        question, retrieved_chunks, expected_answer
    )


def compute_cache_key_func(
    question: str,
    retrieved_chunks: list[str],
    expected_answer: str | None = None,
) -> str:
    """Public wrapper for compute_cache_key."""
    return compute_cache_key(question, retrieved_chunks, expected_answer)
