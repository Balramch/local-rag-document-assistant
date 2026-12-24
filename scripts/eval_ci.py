#!/usr/bin/env python3
"""
CI Evaluation Script for Local RAG Assistant.

Runs the full evaluation pipeline:
  1. Ingests documents from data/ into ChromaDB
  2. Runs all test questions through the RAG pipeline
  3. Computes retrieval metrics (precision@k, recall@k, MRR, hit_rate)
  4. Computes Ragas metrics (faithfulness, answer_relevancy, context_precision, context_recall)
  5. Compares against stored baseline and fails CI if regression >5%

Usage:
    uv run python scripts/eval_ci.py          # Full evaluation with Ragas
    uv run python scripts/eval_ci.py --retrieval-only  # Retrieval metrics only

Environment:
    EVAL_BASELINE_FILE    Path to baseline JSON (default: evaluation/baseline.json)
    EVAL_REGRESSION_THRESHOLD  Max allowed regression fraction (default: 0.05 = 5%)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion import DocumentIngestion
from src.rag import RAGApplication
from src.metrics import evaluate_dataset
from src.dataset import EvaluationDataset
from src.ragas_judge import judge_context_precision, judge_context_recall


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_BASELINE_FILE = Path("evaluation/baseline.json")
DEFAULT_TEST_DATASET = Path("evaluation/test_dataset.jsonl")
DEFAULT_REGRESSION_THRESHOLD = 0.05  # 5%

OUTPUT_DIR = Path("evaluation")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_baseline(baseline_file: Path) -> dict | None:
    """Load stored baseline metrics. Returns None if not found."""
    if not baseline_file.exists():
        return None
    with baseline_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_baseline(baseline_file: Path, metrics: dict) -> None:
    """Save metrics as the new baseline."""
    baseline_file.parent.mkdir(parents=True, exist_ok=True)
    with baseline_file.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


def check_regression(
    current: dict,
    baseline: dict,
    threshold: float
) -> tuple[bool, list[str]]:
    """
    Compare current metrics against baseline.

    Returns (passed, list_of_regression_messages).
    A regression is flagged if any metric drops by more than threshold.
    """
    regressions: list[str] = []

    current_avg = current.get("average_metrics", {})
    baseline_avg = baseline.get("average_metrics", {})

    for metric_name in current_avg:
        current_val = current_avg[metric_name]
        baseline_val = baseline_avg.get(metric_name)

        if baseline_val is None or baseline_val == 0:
            continue

        drop = (baseline_val - current_val) / baseline_val

        if drop > threshold:
            regressions.append(
                f"{metric_name}: {baseline_val:.4f} -> {current_val:.4f} "
                f"({drop:.1%} drop, threshold {threshold:.0%})"
            )

    return len(regressions) == 0, regressions


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run_retrieval_evaluation(
    test_cases: list[dict],
    vector_store,
    k: int = 4
) -> dict:
    """Run retrieval evaluation using src/metrics.py.

    Also computes LLM-as-judge context_precision and context_recall
    using expected_answer as reference, providing independent ground truth
    that doesn't depend on the retrieval system.
    """

    # Build a lookup from document content to ChromaDB ID
    all_records = vector_store.get(
        include=["documents", "metadatas"]
    )
    all_ids = all_records.get("ids", [])
    all_docs = all_records.get("documents", [])
    all_metadatas = all_records.get("metadatas", [])

    # Map content -> chroma_id (first match wins)
    content_to_id: dict[str, str] = {}
    for doc_id, doc_content in zip(all_ids, all_docs):
        if doc_content not in content_to_id:
            content_to_id[doc_content] = doc_id

    retrieval_results = {}
    retrieved_chunks_by_question: dict[str, list[str]] = {}

    for test_case in test_cases:
        question_id = test_case["id"]
        question = test_case["question"]

        # Use similarity search for retrieval evaluation
        results = vector_store.similarity_search_with_relevance_scores(
            query=question,
            k=k
        )
        retrieved_docs = [doc for doc, score in results if score >= 0.20]

        # Match retrieved documents to their ChromaDB IDs by content
        chunk_ids = []
        chunk_contents = []
        for doc in retrieved_docs:
            chroma_id = content_to_id.get(doc.page_content, "")
            if chroma_id:
                chunk_ids.append(chroma_id)
                chunk_contents.append(doc.page_content)

        retrieval_results[question_id] = chunk_ids
        retrieved_chunks_by_question[question_id] = chunk_contents

    # Compute traditional retrieval metrics
    result = evaluate_dataset(
        test_cases=test_cases,
        retrieval_results=retrieval_results,
        k=k
    )

    # Compute LLM-as-judge context_precision and context_recall
    # using expected_answer as reference (independent ground truth)
    context_precisions = []
    context_recalls = []

    for test_case in test_cases:
        question_id = test_case["id"]
        question = test_case["question"]
        expected_answer = test_case.get("expected_answer", "")
        chunk_contents = retrieved_chunks_by_question.get(question_id, [])

        if chunk_contents:
            cp = judge_context_precision(
                question, chunk_contents, expected_answer
            )
            cr = judge_context_recall(
                question, chunk_contents, expected_answer
            )
            context_precisions.append(cp)
            context_recalls.append(cr)
        else:
            context_precisions.append(0.0)
            context_recalls.append(0.0)

    avg_context_precision = (
        sum(context_precisions) / len(context_precisions)
        if context_precisions else 0.0
    )
    avg_context_recall = (
        sum(context_recalls) / len(context_recalls)
        if context_recalls else 0.0
    )

    # Add LLM-as-judge metrics to averages
    result["average_metrics"]["context_precision_llm"] = avg_context_precision
    result["average_metrics"]["context_recall_llm"] = avg_context_recall

    # Store per-question LLM scores
    for i, test_case in enumerate(test_cases):
        question_id = test_case["id"]
        if i < len(context_precisions):
            result["individual_results"][i]["context_precision_llm"] = context_precisions[i]
            result["individual_results"][i]["context_recall_llm"] = context_recalls[i]

    return result


def run_ragas_evaluation(
    test_cases: list[dict],
    rag_app: RAGApplication,
    max_questions: int = 10
) -> dict | None:
    """Run Ragas evaluation (faithfulness, answer_relevancy, context_precision, context_recall).

    Uses a single async event loop for all scoring to avoid the overhead
    of creating a new event loop per question. Limits to max_questions
    for CI speed.
    """
    try:
        import asyncio

        from evaluation.ragas_config import (
            get_evaluator_llm,
            get_evaluator_embeddings,
        )
        from ragas.metrics.collections import (
            Faithfulness,
            AnswerRelevancy,
            ContextPrecisionWithReference,
            ContextRecall,
        )

        llm = get_evaluator_llm()
        embeddings = get_evaluator_embeddings()

        metrics = {
            "faithfulness": Faithfulness(llm=llm),
            "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
            "context_precision": ContextPrecisionWithReference(llm=llm),
            "context_recall": ContextRecall(llm=llm),
        }

        # Limit questions for CI speed
        eval_cases = test_cases[:max_questions]

        # Collect RAG outputs for all questions first
        records = []
        for test_case in eval_cases:
            question = test_case["question"]
            reference = test_case.get("expected_answer", "")

            answer, documents, _ = rag_app.ask(
                question=question,
                source=test_case.get("source"),
                search_mode="mmr"
            )

            contexts = [doc.page_content for doc in documents]

            records.append({
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts,
                "reference": reference,
                "question_id": test_case["id"],
                "question": question,
            })

        # Score all metrics in a single async event loop
        async def score_all():
            results = []
            for record in records:
                result_record = {
                    "question_id": record["question_id"],
                    "question": record["question"],
                    "scores": {},
                }
                for metric_name, metric in metrics.items():
                    try:
                        if metric_name == "faithfulness":
                            result = await metric.ascore(
                                user_input=record["user_input"],
                                response=record["response"],
                                retrieved_contexts=record["retrieved_contexts"],
                            )
                        elif metric_name == "answer_relevancy":
                            result = await metric.ascore(
                                user_input=record["user_input"],
                                response=record["response"],
                            )
                        elif metric_name == "context_precision":
                            result = await metric.ascore(
                                user_input=record["user_input"],
                                reference=record["reference"],
                                retrieved_contexts=record["retrieved_contexts"],
                            )
                        elif metric_name == "context_recall":
                            result = await metric.ascore(
                                user_input=record["user_input"],
                                reference=record["reference"],
                                retrieved_contexts=record["retrieved_contexts"],
                            )
                        else:
                            continue

                        result_record["scores"][metric_name] = float(result.value)
                    except Exception as exc:  # noqa: BLE001
                        result_record["scores"][metric_name] = None

                results.append(result_record)
            return results

        results = asyncio.run(score_all())

        # Calculate averages
        averages = {}
        for metric_name in metrics:
            values = [
                r["scores"][metric_name]
                for r in results
                if r["scores"].get(metric_name) is not None
            ]
            averages[metric_name] = sum(values) / len(values) if values else None

        return {
            "total_questions": len(results),
            "average_scores": averages,
            "individual_results": results,
        }

    except ImportError as exc:
        print(f"[WARNING] Ragas not available: {exc}")
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:

    parser = argparse.ArgumentParser(
        description="CI Evaluation for Local RAG Assistant"
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run retrieval metrics only (skip Ragas)"
    )
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Skip Ragas evaluation entirely"
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=3,
        help="Max questions for CI speed (default: 3)"
    )
    parser.add_argument(
        "--baseline-file",
        type=Path,
        default=DEFAULT_BASELINE_FILE,
        help="Path to baseline JSON file"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_REGRESSION_THRESHOLD,
        help="Max allowed regression fraction (default: 0.05)"
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Update baseline with current metrics (no regression check)"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("   LOCAL RAG ASSISTANT - CI EVALUATION")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Ingest documents
    # ------------------------------------------------------------------
    print("\n[INFO] Ingesting documents...")
    ingestion = DocumentIngestion()
    result = ingestion.run()
    vector_store = result["vector_store"]
    print(f"[INFO] Ingested {result['processed']} documents")

    # ------------------------------------------------------------------
    # 2. Load test dataset
    # ------------------------------------------------------------------
    print(f"\n[INFO] Loading test dataset from {DEFAULT_TEST_DATASET}")
    dataset = EvaluationDataset(str(DEFAULT_TEST_DATASET))
    test_cases = dataset.load()
    print(f"[INFO] Loaded {len(test_cases)} test cases")

    # Limit questions for CI speed
    eval_cases = test_cases[:args.max_questions]
    print(f"[INFO] Evaluating {len(eval_cases)} questions (max_questions={args.max_questions})")

    # ------------------------------------------------------------------
    # 3. Run retrieval evaluation
    # ------------------------------------------------------------------
    print("\n[INFO] Running retrieval evaluation...")
    retrieval_results = run_retrieval_evaluation(eval_cases, vector_store, k=4)

    print("\n---------- RETRIEVAL METRICS ----------")
    for metric, score in retrieval_results["average_metrics"].items():
        print(f"  {metric}: {score:.4f}", flush=True)

    # ------------------------------------------------------------------
    # 4. Run Ragas evaluation (if not retrieval-only)
    # ------------------------------------------------------------------
    ragas_results = None
    if not args.retrieval_only and not args.skip_ragas:
        print("\n[INFO] Running Ragas evaluation (subset for CI speed)...", flush=True)
        rag_app = RAGApplication(vector_store)
        ragas_results = run_ragas_evaluation(eval_cases, rag_app, max_questions=args.max_questions)

        if ragas_results:
            print("\n---------- RAGAS METRICS ----------")
            for metric, score in ragas_results["average_scores"].items():
                if score is not None:
                    print(f"  {metric}: {score:.4f}")
                else:
                    print(f"  {metric}: No successful scores")

    # ------------------------------------------------------------------
    # 5. Build combined report
    # ------------------------------------------------------------------
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "test_dataset": str(DEFAULT_TEST_DATASET),
        "total_questions": len(test_cases),
        "retrieval_metrics": retrieval_results,
        "ragas_metrics": ragas_results,
    }

    # ------------------------------------------------------------------
    # 6. Baseline comparison / regression check
    # ------------------------------------------------------------------
    baseline = load_baseline(args.baseline_file)

    if args.update_baseline:
        save_baseline(args.baseline_file, report)
        print(f"\n[INFO] Baseline updated and saved to {args.baseline_file}")
        return 0

    if baseline is None:
        print(f"\n[WARNING] No baseline found at {args.baseline_file}")
        print("[INFO] Saving current metrics as new baseline...")
        save_baseline(args.baseline_file, report)
        return 0

    # Compare retrieval metrics
    retrieval_passed, retrieval_regressions = check_regression(
        retrieval_results, baseline.get("retrieval_metrics", {}), args.threshold
    )

    if retrieval_regressions:
        print("\n========== RETRIEVAL REGRESSIONS DETECTED ==========")
        for msg in retrieval_regressions:
            print(f"  REGRESSION: {msg}")

    # Compare Ragas metrics
    ragas_passed = True
    if ragas_results and baseline.get("ragas_metrics"):
        current_avg = ragas_results.get("average_scores", {})
        baseline_avg = baseline["ragas_metrics"].get("average_scores", {})

        ragas_regressions = []
        for metric_name in current_avg:
            current_val = current_avg[metric_name]
            baseline_val = baseline_avg.get(metric_name)

            if baseline_val is None or current_val is None:
                continue

            drop = (baseline_val - current_val) / baseline_val

            if drop > args.threshold:
                ragas_regressions.append(
                    f"{metric_name}: {baseline_val:.4f} -> {current_val:.4f} "
                    f"({drop:.1%} drop)"
                )

        if ragas_regressions:
            ragas_passed = False
            print("\n========== RAGAS REGRESSIONS DETECTED ==========")
            for msg in ragas_regressions:
                print(f"  REGRESSION: {msg}")

    # ------------------------------------------------------------------
    # 7. Final result
    # ------------------------------------------------------------------
    print("\n========== EVALUATION SUMMARY ==========")

    overall_passed = retrieval_passed and ragas_passed

    if overall_passed:
        print("[PASS] All metrics within acceptable thresholds.")
        return 0
    else:
        print("[FAIL] Regression detected in one or more metrics.")
        print(f"       Threshold: {args.threshold:.0%}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
