"""Retrieval Evaluation Harness.

Evaluates retrieval quality against a golden dataset of
question -> relevant document ID pairs.

Metrics:
  * Precision@K — fraction of retrieved docs that are relevant
  * Recall@K — fraction of relevant docs that are retrieved
  * MRR — Mean Reciprocal Rank
  * Hit Rate@K — fraction of questions with at least one relevant doc in top-K

Usage:
    uv run python scripts/eval_retrieval.py
    uv run python scripts/eval_retrieval.py --k 5 --dataset evaluation/golden_dataset.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion import DocumentIngestion  # noqa: E402


def load_golden_dataset(path: Path) -> list[dict]:
    """Load a JSONL golden dataset.

    Each line: {"question": "...", "relevant_document_ids": ["doc1", "doc2"], ...}
    """
    questions = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            questions.append(json.loads(line))
    return questions


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not retrieved_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    relevant_retrieved = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return relevant_retrieved / len(top_k)


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    relevant_retrieved = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return relevant_retrieved / len(relevant_ids)


def mrr_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    top_k = retrieved_ids[:k]
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    top_k = retrieved_ids[:k]
    return 1.0 if any(doc_id in relevant_ids for doc_id in top_k) else 0.0


def evaluate(
    ingestion: DocumentIngestion,
    dataset: list[dict],
    k: int = 5,
    search_mode: str = "mmr",
) -> dict:
    """Run retrieval evaluation against the golden dataset.

    Returns a dict of aggregate metrics and per-question results.
    """
    precisions = []
    recalls = []
    mrrs = []
    hit_rates = []
    per_question = []

    for item in dataset:
        question = item["question"]
        relevant_ids = set(item.get("relevant_document_ids", []))

        # Retrieve documents using the ingestion pipeline.
        if search_mode == "hybrid":
            docs = ingestion.hybrid_search(question=question, k=k)
        elif search_mode == "mmr":
            docs = ingestion.vector_store.max_marginal_relevance_search(
                query=question,
                k=k,
                fetch_k=config.mmr_fetch_k,
                lambda_mult=config.mmr_lambda,
            )
        else:
            results = ingestion.vector_store.similarity_search_with_relevance_scores(
                query=question, k=k
            )
            docs = [doc for doc, score in results if score >= config.min_relevance_score]

        retrieved_ids = [
            doc.metadata.get("document_id", "") for doc in docs if doc.metadata
        ]

        p = precision_at_k(retrieved_ids, relevant_ids, k)
        r = recall_at_k(retrieved_ids, relevant_ids, k)
        m = mrr_at_k(retrieved_ids, relevant_ids, k)
        h = hit_rate_at_k(retrieved_ids, relevant_ids, k)

        precisions.append(p)
        recalls.append(r)
        mrrs.append(m)
        hit_rates.append(h)

        per_question.append(
            {
                "question": question,
                "relevant_ids": sorted(relevant_ids),
                "retrieved_ids": retrieved_ids,
                "precision_at_k": p,
                "recall_at_k": r,
                "mrr": m,
                "hit_rate": h,
            }
        )

    n = len(dataset)

    # Per-source breakdown
    source_metrics: dict[str, dict] = {}
    for pq in per_question:
        # Associate each question with its retrieved source documents.
        # We use retrieved_ids as a proxy for source; in a full deployment
        # the golden dataset would map questions to source names directly.
        for doc_id in pq["retrieved_ids"]:
            source = doc_id if doc_id else "unknown"
            if source not in source_metrics:
                source_metrics[source] = {
                    "precision_at_k": [],
                    "recall_at_k": [],
                    "mrr": [],
                    "hit_rate": [],
                    "question_count": 0,
                }
            source_metrics[source]["precision_at_k"].append(pq["precision_at_k"])
            source_metrics[source]["recall_at_k"].append(pq["recall_at_k"])
            source_metrics[source]["mrr"].append(pq["mrr"])
            source_metrics[source]["hit_rate"].append(pq["hit_rate"])
            source_metrics[source]["question_count"] += 1

    source_breakdown = {}
    for source, metrics in source_metrics.items():
        n_q = metrics["question_count"]
        source_breakdown[source] = {
            "question_count": n_q,
            "precision_at_k": (
                sum(metrics["precision_at_k"]) / n_q if n_q else 0.0
            ),
            "recall_at_k": sum(metrics["recall_at_k"]) / n_q if n_q else 0.0,
            "mrr": sum(metrics["mrr"]) / n_q if n_q else 0.0,
            "hit_rate_at_k": sum(metrics["hit_rate"]) / n_q if n_q else 0.0,
        }

    return {
        "n_questions": n,
        "k": k,
        "search_mode": search_mode,
        "precision_at_k": sum(precisions) / n if n else 0.0,
        "recall_at_k": sum(recalls) / n if n else 0.0,
        "mrr": sum(mrrs) / n if n else 0.0,
        "hit_rate_at_k": sum(hit_rates) / n if n else 0.0,
        "per_question": per_question,
        "source_breakdown": source_breakdown,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval quality against a golden dataset."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evaluation/golden_dataset.jsonl"),
        help="Path to golden dataset JSONL file.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of top documents to evaluate (Precision@K, etc.).",
    )
    parser.add_argument(
        "--search-mode",
        choices=["mmr", "similarity", "hybrid"],
        default="mmr",
        help="Retrieval search mode to evaluate.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write detailed results to this JSON file.",
    )

    args = parser.parse_args()

    if not args.dataset.exists():
        print(f"ERROR: Golden dataset not found: {args.dataset}", file=sys.stderr)
        print(
            "Create one with one JSON object per line: "
            '{"question": "...", "relevant_document_ids": ["doc_id"]}',
            file=sys.stderr,
        )
        sys.exit(1)

    ingestion = DocumentIngestion()

    print(f"Loading golden dataset: {args.dataset}")
    dataset = load_golden_dataset(args.dataset)
    print(f"Questions: {len(dataset)} | k={args.k} | mode={args.search_mode}")
    print()

    results = evaluate(ingestion, dataset, k=args.k, search_mode=args.search_mode)

    print(f"{'Metric':<20} {'Value':>10}")
    print("-" * 32)
    print(f"{'Precision@K':<20} {results['precision_at_k']:>10.3f}")
    print(f"{'Recall@K':<20} {results['recall_at_k']:>10.3f}")
    print(f"{'MRR':<20} {results['mrr']:>10.3f}")
    print(f"{'Hit Rate@K':<20} {results['hit_rate_at_k']:>10.3f}")
    print()

    # Per-source breakdown
    source_breakdown = results.get("source_breakdown", {})
    if source_breakdown:
        print(f"{'Source Breakdown':<25} {'Questions':>10} {'P@K':>8} {'R@K':>8} {'MRR':>8} {'Hit@K':>8}")
        print("-" * 75)
        for source, metrics in sorted(
            source_breakdown.items(), key=lambda x: -x[1]["question_count"]
        ):
            print(
                f"{source:<25} {metrics['question_count']:>10} "
                f"{metrics['precision_at_k']:>8.3f} {metrics['recall_at_k']:>8.3f} "
                f"{metrics['mrr']:>8.3f} {metrics['hit_rate_at_k']:>8.3f}"
            )
        print()

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Detailed results written to: {args.output}")


if __name__ == "__main__":
    from config import config

    main()
