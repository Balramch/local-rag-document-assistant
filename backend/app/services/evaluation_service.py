"""Real-time per-message Ragas evaluation service.

Evaluates individual chat responses using Ollama (qwen3:8b) as the
evaluator LLM. Computes faithfulness and answer_relevancy scores.
"""

from __future__ import annotations
import os
import json
import re
import urllib.request
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434"
)
# OLLAMA_BASE_URL = "http://127.0.0.1:11434"
EVALUATOR_MODEL = os.getenv(
    "EVALUATOR_MODEL",
    "llama3.1:8b"
)


class RagasEvaluator:
    """Evaluates a single RAG response using Ollama directly."""

    def __init__(self) -> None:
        self._base_url = OLLAMA_BASE_URL
        self._model = EVALUATOR_MODEL

    def _call_ollama(self, prompt: str) -> str:
        """Call Ollama generate API and return response text."""
        data = json.dumps(
            {
                "model": self._model,
                "prompt": prompt,
                "stream": False,
                "temperature": 0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/api/generate",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode())
        return result.get("response", "")

    def evaluate(
        self,
        question: str,
        response: str,
        contexts: list[str],
        reference: str | None = None,
    ) -> dict:
        """Evaluate a RAG response using Ollama as the judge."""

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
        faithfulness_text = self._call_ollama(faithfulness_prompt)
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
        relevancy_text = self._call_ollama(relevancy_prompt)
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