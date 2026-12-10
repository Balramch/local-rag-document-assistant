
import asyncio
import json
from pathlib import Path
from datetime import datetime, timezone

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
)

from evaluation.ragas_config import (
    get_evaluator_llm,
    get_evaluator_embeddings,
)


INPUT_FILE = Path("evaluation/ragas_dataset.jsonl")
OUTPUT_FILE = Path("evaluation/ragas_results.json")


def load_records():
    """Load and validate evaluation records."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    records = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}"
                ) from error

            required = [
                "user_input",
                "response",
                "retrieved_contexts",
                "reference",
            ]

            missing = [
                key for key in required
                if key not in record
            ]

            if missing:
                raise ValueError(
                    f"Missing fields on line {line_number}: {missing}"
                )

            if not isinstance(record["retrieved_contexts"], list):
                raise ValueError(
                    f"retrieved_contexts must be a list: line {line_number}"
                )

            if not record["retrieved_contexts"]:
                raise ValueError(
                    f"No retrieved contexts: line {line_number}"
                )

            records.append(record)

    if not records:
        raise ValueError("Evaluation dataset is empty.")

    return records


async def score_metric(metric, metric_name, record):
    """Call each metric with its own required arguments."""

    if metric_name == "faithfulness":
        return await metric.ascore(
            user_input=record["user_input"],
            response=record["response"],
            retrieved_contexts=record["retrieved_contexts"],
        )

    elif metric_name == "answer_relevancy":
        return await metric.ascore(
            user_input=record["user_input"],
            response=record["response"],
        )

    elif metric_name == "context_precision":
        return await metric.ascore(
            user_input=record["user_input"],
            reference=record["reference"],
            retrieved_contexts=record["retrieved_contexts"],
        )

    elif metric_name == "context_recall":
        return await metric.ascore(
            user_input=record["user_input"],
            reference=record["reference"],
            retrieved_contexts=record["retrieved_contexts"],
        )

    raise ValueError(f"Unknown metric: {metric_name}")


async def main():

    print("[INFO] Initializing evaluator...")

    llm = get_evaluator_llm()
    embeddings = get_evaluator_embeddings()

    metrics = {
        "faithfulness": Faithfulness(llm=llm),

        "answer_relevancy": AnswerRelevancy(
            llm=llm,
            embeddings=embeddings,
        ),

        "context_precision": ContextPrecisionWithReference(
            llm=llm,
        ),

        "context_recall": ContextRecall(
            llm=llm,
        ),
    }

    records = load_records()

    evaluation_results = []

    for index, record in enumerate(records, start=1):

        print(
            f"\n[{index}/{len(records)}] "
            f"{record['user_input']}"
        )

        result_record = {
            "user_input": record["user_input"],
            "scores": {},
            "errors": {},
        }

        for metric_name, metric in metrics.items():

            try:
                result = await score_metric(
                    metric,
                    metric_name,
                    record,
                )

                score = float(result.value)

                result_record["scores"][metric_name] = score

                print(f"{metric_name}: {score:.4f}")

            except Exception as error:

                result_record["errors"][metric_name] = str(error)

                print(
                    f"[ERROR] {metric_name}: {error}"
                )

        evaluation_results.append(result_record)

    # Calculate average scores.
    averages = {}

    for metric_name in metrics:

        values = [
            item["scores"][metric_name]
            for item in evaluation_results
            if metric_name in item["scores"]
        ]

        averages[metric_name] = (
            sum(values) / len(values)
            if values else None
        )

    # Build evaluation report.
    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "model": "qwen3:8b",

        "total_questions": len(records),

        "average_scores": averages,

        "results": evaluation_results,
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n========== EVALUATION SUMMARY ==========")

    for metric_name, score in averages.items():

        if score is not None:
            print(f"{metric_name}: {score:.4f}")
        else:
            print(f"{metric_name}: No successful scores")

    print(f"\n[COMPLETE] Report saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
