
from src.ingestion import DocumentIngestion
from src.rag import RAGApplication


def main():

    print("=" * 60)
    print("       LOCAL RAG DOCUMENT ASSISTANT")
    print("=" * 60)

    # ======================================
    # STEP 1: Document ingestion
    # ======================================

    ingestion = DocumentIngestion()

    result = ingestion.run()
    vector_store = result["vector_store"]

    # ======================================
    # STEP 2: Initialize RAG application
    # ======================================

    rag = RAGApplication(vector_store)

    print("\n[INFO] RAG application is ready!")

    print("\nCommands:")
    print("  /mode mmr")
    print("  /mode similarity")
    print("  /source kubernetes.txt")
    print("  /source all")
    print("  exit")

    # Application configuration
    search_mode = "mmr"
    source = None

    # ======================================
    # STEP 3: Interactive CLI
    # ======================================

    while True:

        try:

            question = input("\nYou: ").strip()

            # Exit application
            if question.lower() in ["exit", "quit"]:

                print("\nGoodbye!")

                break

            # Ignore empty input
            if not question:

                continue

            # ==================================
            # Change retrieval mode
            # ==================================

            if question.startswith("/mode "):

                selected_mode = question.split(
                    " ", 1
                )[1].strip().lower()

                if selected_mode not in [
                    "mmr",
                    "similarity"
                ]:

                    print(
                        "[ERROR] Invalid mode. "
                        "Use mmr or similarity."
                    )

                    continue

                search_mode = selected_mode

                print(
                    f"[INFO] Retrieval mode: {search_mode}"
                )

                continue

            # ==================================
            # Change document source
            # ==================================

            if question.startswith("/source "):

                selected_source = question.split(
                    " ", 1
                )[1].strip()

                if not selected_source:

                    print("[ERROR] Please specify a source.")

                    continue

                source = (
                    None
                    if selected_source.lower() == "all"
                    else selected_source
                )

                print(
                    f"[INFO] Source filter: "
                    f"{source or 'All documents'}"
                )

                continue

            # ==================================
            # STEP 4: Execute RAG pipeline
            # ==================================

            print("\n[INFO] Retrieving documents...")

            answer, documents = rag.ask(
                question=question,
                source=source,
                search_mode=search_mode
            )

            # ==================================
            # STEP 5: Display answer
            # ==================================

            print("\nAssistant:")

            print(answer)

            # ==================================
            # STEP 6: Display reranking results
            # ==================================

            print("\nReranked Sources:")

            if rag.last_results:

                for score, doc in rag.last_results:

                    print(
                        f"\nReranker score: {float(score):.4f}"
                    )

                    print(
                        f"Source: "
                        f"{doc.metadata.get('source', 'Unknown')}"
                    )

                    print(
                        f"Content: "
                        f"{doc.page_content[:200]}"
                    )

                    print("-" * 50)

            else:

                print("No relevant documents found.")

            # ==================================
            # STEP 7: Display retrieved sources
            # ==================================

            print("\nRetrieved Sources:")

            if documents:

                for doc in documents:

                    print(
                        f"- {doc.metadata.get('source', 'Unknown')}"
                    )

            else:

                print("No sources retrieved.")

            print("\n" + "=" * 60)

        except KeyboardInterrupt:

            print("\n\n[INFO] Application interrupted.")

            break

        except Exception as error:

            print(
                f"\n[ERROR] RAG execution failed: {error}"
            )


if __name__ == "__main__":

    main()
