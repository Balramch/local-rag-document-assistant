
from src.ingestion import DocumentIngestion
from src.rag import RAGApplication


def main():

    print("=" * 60)
    print("       LOCAL RAG DOCUMENT ASSISTANT")
    print("=" * 60)

<<<<<<< HEAD
    # Step 1: Synchronize documents
    ingestion = DocumentIngestion()
    vector_store = ingestion.run()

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
=======
    # STEP 1: Initialize document ingestion
    ingestion = DocumentIngestion()

    # STEP 2: Load, split, embed and store documents
    vector_store = ingestion.run()

    # STEP 3: Initialize RAG application
    rag = RAGApplication(vector_store)

    print("\n[INFO] RAG application is ready!")
    print("Ask questions about your documents.")
    print("Type 'exit' to quit.\n")

    # STEP 4: Interactive question-answering loop
    while True:

        question = input("You: ").strip()
>>>>>>> origin/main

        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not question:
            continue

<<<<<<< HEAD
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
=======
        answer, sources = rag.ask(question)
>>>>>>> origin/main

        print("\nAssistant:")
        print(answer)

<<<<<<< HEAD
        print("\nReranked Sources:")

        for score, doc in rag.last_results:

            print(f"Reranker score: {float(score):.4f}")
            print(f"Source: {doc.metadata.get('source')}")
            print(f"Content: {doc.page_content[:200]}")
            print("-" * 50)
=======
        print("\nRetrieved Sources:")

        for doc in sources:
            print(f"- {doc.metadata.get('source', 'Unknown')}")

        print("\n" + "=" * 60)
>>>>>>> origin/main


if __name__ == "__main__":
    main()
