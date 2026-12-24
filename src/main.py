
from src.ingestion import DocumentIngestion
from src.rag import RAGApplication


def main():

    print("=" * 60)
    print("       LOCAL RAG DOCUMENT ASSISTANT")
    print("=" * 60)

    # Step 1: Synchronize documents
    ingestion = DocumentIngestion()
    result = ingestion.run()
    vector_store = result["vector_store"]

    # Step 2: Initialize RAG application
    rag = RAGApplication(vector_store)

    print("\nRAG application is ready!")
    print("\nCommands:")
    print("  /mode mmr")
    print("  /mode similarity")
    print("  /source kubernetes.txt")
    print("  /source all")
    print("  exit")

    search_mode = "mmr"
    source = None

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not question:
            continue

        # Change retrieval mode
        if question.startswith("/mode "):

            search_mode = question.split(" ", 1)[1].strip()

            if search_mode not in ["mmr", "similarity"]:
                print("Invalid mode. Use mmr or similarity.")
                search_mode = "mmr"
                continue

            print(f"[INFO] Retrieval mode: {search_mode}")
            continue

        # Filter by document source
        if question.startswith("/source "):

            selected_source = question.split(" ", 1)[1].strip()

            source = (
                None if selected_source.lower() == "all"
                else selected_source
            )

            print(f"[INFO] Source filter: {source or 'All documents'}")
            continue

        # Ask RAG
        answer, documents = rag.ask(
            question,
            source=source,
            search_mode=search_mode
        )

        print("\nAssistant:")
        print(answer)

        print("\nReranked Sources:")

        for score, doc in rag.last_results:

            print(f"Reranker score: {float(score):.4f}")
            print(f"Source: {doc.metadata.get('source')}")
            print(f"Content: {doc.page_content[:200]}")
            print("-" * 50)


if __name__ == "__main__":
    main()
