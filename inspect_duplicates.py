
from collections import Counter

from src.ingestion import DocumentIngestion


def main():
    ingestion = DocumentIngestion()
    result = ingestion.run()
    vector_store = result["vector_store"]

    records = vector_store.get(
        include=["documents", "metadatas"]
    )

    contents = records["documents"]
    counts = Counter(contents)

    print("\nDuplicate chunks:")

    for content, count in counts.items():
        if count > 1:
            print(f"\nOccurrences: {count}")
            print(content[:300])
            print("-" * 50)

    print(f"\nTotal chunks: {len(contents)}")
    print(f"Unique chunks: {len(counts)}")


if __name__ == "__main__":
    main()
