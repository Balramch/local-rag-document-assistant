
print("[DEBUG] inspect_retrieval.py is executing")

from src.ingestion import DocumentIngestion
from src.rag import RAGApplication


def main():
    print("[INFO] Starting retrieval inspection...")

    ingestion = DocumentIngestion()

    print("[INFO] Running ingestion...")
    result = ingestion.run()
    vector_store = result["vector_store"]

    print("[INFO] Initializing RAG...")
    rag = RAGApplication(vector_store)

    questions = [
        "What are the main Kubernetes control plane components?",
        "What is the responsibility of kube-scheduler?",
        "How does Docker networking work?",
    ]

    for question in questions:
        print("\n" + "=" * 80)
        print("QUESTION:", question)
        print("=" * 80)

        documents = rag.retrieve(
            question=question,
            search_mode="mmr",
        )

        print("Retrieved documents:", len(documents))

        for rank, (score, doc) in enumerate(
            rag.last_results, start=1
        ):
            print(f"\nRank: {rank}")
            print(f"Score: {float(score):.4f}")
            print(f"Source: {doc.metadata.get('source')}")
            print(doc.page_content)


if __name__ == "__main__":
    main()
