
"""Real-time per-message Ragas evaluation service.

Evaluates individual chat responses using vLLM (OpenAI-compatible API) as the
evaluator LLM. Computes faithfulness and answer_relevancy scores.
"""

from __future__ import annotations
import os
import json
import re
import urllib.request
from urllib.error import HTTPError, URLError

VLLM_BASE_URL = os.getenv(
    "VLLM_BASE_URL",
    "http://127.0.0.1:8000"
)
EVALUATOR_MODEL = os.getenv(
    "EVALUATOR_MODEL",
    "Qwen/Qwen3-8B"
)


class RagasEvaluator:
    """Evaluates a single RAG response using vLLM (OpenAI-compatible API)."""

    def __init__(self) -> None:
        self._base_url = VLLM_BASE_URL.rstrip("/")
        self._model = EVALUATOR_MODEL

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

    def evaluate(
        self,
        question: str,
        response: str,
        contexts: list[str],
        reference: str | None = None,
    ) -> dict:
        """Evaluate a RAG response using vLLM as the judge."""

        # Faithfulness: does the answer stay grounded in context?
        faithfulness_prompt = (
            "You are an expert evaluator. Given the question, answer, "
            "and retrieved context, rate the FAITHFULNESS of the answer "
            "from 0 to 1. Faithfulness measures whether the answer is "
            "supported by the retrieved context (no hallucination).\n\n"
            f"Question: {question}\n"
            f"Context: {chr(10).join(contexts)}\n"
            f"Answer: {response}\n\n"
            "Score (0-1, just the number):"
        )
        faithfulness_text = self._call_vllm(faithfulness_prompt)
        faithfulness = self._parse_score(faithfulness_text)

        # Answer relevancy: does the answer address the question?
        relevancy_prompt = (
            "You are an expert evaluator. Given the question and answer, "
            "rate the ANSWER RELEVANCY from 0 to 1. Answer relevancy "
            "measures whether the answer directly addresses the question.\n\n"
            f"Question: {question}\n"
            f"Answer: {response}\n\n"
            "Score (0-1, just the number):"
        )
        relevancy_text = self._call_vllm(relevancy_prompt)
        answer_relevancy = self._parse_score(relevancy_text)

        return {
            "faithfulness": faithfulness,
            "answer_relevancy": answer_relevancy,
            "context_precision": None,
            "context_recall": None,
        }

    @staticmethod
    def _parse_score(text: str) -> float | None:
        """Parse a numeric score from text."""
        try:
            match = re.search(r"(\d+\.?\d*)", text)
            if match:
                val = float(match.group(1))
                return max(0.0, min(1.0, val))
        except Exception:
            pass
        return None


ragas_evaluator = RagasEvaluator()


def evaluate_message(
    question: str,
    response: str,
    contexts: list[str],
    reference: str | None = None,
) -> dict:
    """Convenience function to evaluate a single RAG response."""
    return ragas_evaluator.evaluate(question, response, contexts, reference)
