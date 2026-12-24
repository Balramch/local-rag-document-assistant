
from src.ingestion import DocumentIngestion


def main():

    # Initialize ingestion and connect to ChromaDB
    ingestion = DocumentIngestion()
    result = ingestion.run()
    vector_store = result["vector_store"]

    # Retrieve all indexed records
    records = vector_store.get(
        include=["documents", "metadatas"]
    )

    print("\n========== INDEXED CHUNKS ==========")

    for index, chunk_id in enumerate(records["ids"]):

        metadata = records["metadatas"][index]
        content = records["documents"][index]

        print("\n" + "=" * 60)

        print(f"Chunk ID: {chunk_id}")
        print(f"Source: {metadata.get('source')}")
        print(f"Chunk Index: {metadata.get('chunk_index')}")

        print("\nContent:")
        print(content[:400])

    print("\nTotal indexed chunks:", len(records["ids"]))


if __name__ == "__main__":
    main()
p