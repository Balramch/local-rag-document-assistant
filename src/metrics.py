
# src/metrics.py

from typing import Sequence


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int
) -> float:
    """
    Calculate Precision@K.

    Precision@K = relevant retrieved chunks / K
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    retrieved = list(retrieved_ids[:k])
    relevant = set(relevant_ids)

    relevant_retrieved = sum(
        1 for chunk_id in retrieved
        if chunk_id in relevant
    )

    return relevant_retrieved / k


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int
) -> float:
    """
    Calculate Recall@K.

    Recall@K = relevant retrieved chunks / total relevant chunks
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant = set(relevant_ids)

    if not relevant:
        raise ValueError("relevant_ids cannot be empty")

    retrieved = set(retrieved_ids[:k])

    relevant_retrieved = len(retrieved.intersection(relevant))

    return relevant_retrieved / len(relevant)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str]
) -> float:
    """
    Calculate Reciprocal Rank for one query.

    RR = 1 / rank of first relevant result.
    """

    relevant = set(relevant_ids)

    if not relevant:
        raise ValueError("relevant_ids cannot be empty")

    for rank, chunk_id in enumerate(retrieved_ids, start=1):

        if chunk_id in relevant:
            return 1 / rank

    return 0.0


def hit_rate_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int
) -> float:
    """
    Returns 1 if at least one relevant chunk is retrieved,
    otherwise returns 0.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant = set(relevant_ids)

    if not relevant:
        raise ValueError("relevant_ids cannot be empty")

    retrieved = set(retrieved_ids[:k])

    return float(bool(retrieved.intersection(relevant)))


def evaluate_retrieval(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int = 4
) -> dict:
    """
    Calculate all retrieval metrics for one question.
    """

    return {
        "precision_at_k": precision_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "recall_at_k": recall_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "mrr": reciprocal_rank(
            retrieved_ids, relevant_ids
        ),
        "hit_rate_at_k": hit_rate_at_k(
            retrieved_ids, relevant_ids, k
        )
    }


def evaluate_dataset(
    test_cases: list[dict],
    retrieval_results: dict[str, list[str]],
    k: int = 4
) -> dict:
    """
    Calculate average retrieval metrics across test questions.

    test_cases:
        [{"id": "q1", "relevant_chunk_ids": [...]}]

    retrieval_results:
        {"q1": ["chunk_001", "chunk_002", ...]}
    """

    if not test_cases:
        raise ValueError("test_cases cannot be empty")

    results = []

    for test_case in test_cases:

        question_id = test_case["id"]
        relevant_ids = test_case["relevant_chunk_ids"]

        if question_id not in retrieval_results:
            raise ValueError(
                f"Missing retrieval results for {question_id}"
            )

        retrieved_ids = retrieval_results[question_id]

        metrics = evaluate_retrieval(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
            k=k
        )

        metrics["question_id"] = question_id

        results.append(metrics)

    metric_names = [
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "hit_rate_at_k"
    ]

    averages = {
        metric: sum(item[metric] for item in results) / len(results)
        for metric in metric_names
    }

    return {
        "total_questions": len(results),
        "k": k,
        "average_metrics": averages,
        "individual_results": results
    }
