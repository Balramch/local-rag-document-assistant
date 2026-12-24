
import json

from src.ingestion import DocumentIngestion
from src.rag import RAGApplication
from src.metrics import evaluate_dataset


TOP_K = 4


def get_chunk_id(doc):
    """
    Reconstruct the stable ChromaDB ID.

    This must match generate_chunk_id() in ingestion.py.
    """

    from src.ingestion import DocumentIngestion

    source = doc.metadata["source"]
    chunk_index = doc.metadata["chunk_index"]

    return DocumentIngestion.generate_chunk_id(
        source,
        chunk_index,
        doc.page_content
    )


def retrieve_documents(rag, question, mode, use_reranker=False):

    vector_store = rag.vector_store

    if mode == "similarity":

        results = vector_store.similarity_search_with_relevance_scores(
            query=question,
            k=TOP_K
        )

        documents = [doc for doc, score in results]

    elif mode == "mmr":

        documents = vector_store.max_marginal_relevance_search(
            query=question,
            k=TOP_K,
            fetch_k=20,
            lambda_mult=0.5
        )

    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # Optional cross-encoder reranking
    if use_reranker and documents:

        pairs = [
            (question, doc.page_content)
            for doc in documents
        ]

        scores = rag.reranker.predict(pairs)

        ranked = sorted(
            zip(scores, documents),
            key=lambda item: float(item[0]),
            reverse=True
        )

        documents = [doc for score, doc in ranked]

    return documents


def main():

    # Connect to existing ChromaDB
    ingestion = DocumentIngestion()
    result = ingestion.run()
    vector_store = result["vector_store"]

    rag = RAGApplication(vector_store)

    # Load ground-truth dataset
    with open("evaluation/test_dataset.json", "r") as file:
        test_cases = json.load(file)

    strategies = {
        "similarity": {
            "mode": "similarity",
            "reranker": False
        },
        "mmr": {
            "mode": "mmr",
            "reranker": False
        },
        "mmr_reranker": {
            "mode": "mmr",
            "reranker": True
        }
    }

    all_reports = {}

    for strategy_name, config in strategies.items():

        print(f"\nEvaluating: {strategy_name}")

        retrieval_results = {}

        for test_case in test_cases:

            question_id = test_case["id"]
            question = test_case["question"]

            documents = retrieve_documents(
                rag=rag,
                question=question,
                mode=config["mode"],
                use_reranker=config["reranker"]
            )

            chunk_ids = [
                get_chunk_id(doc)
                for doc in documents
            ]

            retrieval_results[question_id] = chunk_ids

            print(f"\nQuestion: {question}")
            print(f"Retrieved chunks: {len(chunk_ids)}")

        report = evaluate_dataset(
            test_cases=test_cases,
            retrieval_results=retrieval_results,
            k=TOP_K
        )

        all_reports[strategy_name] = report

    # Print comparison
    print("\n========== RETRIEVAL COMPARISON ==========")

    for strategy, report in all_reports.items():

        print(f"\nStrategy: {strategy}")

        for metric, score in report["average_metrics"].items():

            print(f"{metric}: {score:.4f}")

    # Save evaluation report
    with open(
        "evaluation/evaluation_results.json",
        "w"
    ) as file:

        json.dump(all_reports, file, indent=4)

    print("\nEvaluation report saved!")


if __name__ == "__main__":
    main()
