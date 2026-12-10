
from src.ingestion import DocumentIngestion
from src.rag import RAGApplication


def main():

    print("=" * 60)
    print("       LOCAL RAG DOCUMENT ASSISTANT")
    print("=" * 60)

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

        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not question:
            continue

        answer, sources = rag.ask(question)

        print("\nAssistant:")
        print(answer)

        print("\nRetrieved Sources:")

        for doc in sources:
            print(f"- {doc.metadata.get('source', 'Unknown')}")

        print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
