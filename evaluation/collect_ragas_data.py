
import json
from pathlib import Path

from src.ingestion import DocumentIngestion
from src.rag import RAGApplication
from src.dataset import EvaluationDataset


def main():
    # Initialize the existing RAG application.
    ingestion = DocumentIngestion()
    result = ingestion.run()
    vector_store = result["vector_store"]

    rag = RAGApplication(vector_store)

    # Load the manually prepared evaluation dataset.
    dataset = EvaluationDataset(
        "evaluation/test_dataset.jsonl"
    )
    test_cases = dataset.load()

    # Collect actual RAG outputs for RAGAS.
    ragas_records = []

    for case in test_cases:
        question = case["question"]

        print(f"\nEvaluating: {question}")

        answer, documents = rag.ask(
            question=question,
            source=case.get("source"),
            search_mode="mmr"
        )

        contexts = [
            doc.page_content for doc in documents
        ]

        record = {
            "user_input": question,
            "response": answer,
            "retrieved_contexts": contexts,
            "reference": case["expected_answer"]
        }

        ragas_records.append(record)

    # Save the collected records.
    output_path = Path(
        "evaluation/ragas_dataset.jsonl"
    )
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as file:
        for record in ragas_records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print(
        f"\n[COMPLETE] Collected {len(ragas_records)} records."
    )
    print(f"[OUTPUT] {output_path}")


if __name__ == "__main__":
    main()
