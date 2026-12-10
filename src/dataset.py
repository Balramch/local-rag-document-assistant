
import json
from pathlib import Path


class EvaluationDataset:

    def __init__(self, dataset_path):

        self.dataset_path = Path(dataset_path)

    def load(self):

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.dataset_path}"
            )

        test_cases = []

        with self.dataset_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)

                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON on line {line_number}: {error}"
                    )

                self.validate_record(record, line_number)

                test_cases.append(record)

        if not test_cases:
            raise ValueError("Evaluation dataset is empty.")

        self.validate_unique_ids(test_cases)

        return test_cases

    @staticmethod
    def validate_record(record, line_number):

        required_fields = [
            "id",
            "question",
            "expected_answer",
            "relevant_chunk_ids",
            "source",
            "category",
            "difficulty"
        ]

        for field in required_fields:

            if field not in record:
                raise ValueError(
                    f"Missing '{field}' on line {line_number}"
                )

        if not isinstance(record["relevant_chunk_ids"], list):
            raise ValueError(
                f"relevant_chunk_ids must be a list on line {line_number}"
            )

        if not record["relevant_chunk_ids"]:
            raise ValueError(
                f"No relevant chunk IDs on line {line_number}"
            )

        if not record["question"].strip():
            raise ValueError(
                f"Question cannot be empty on line {line_number}"
            )

    @staticmethod
    def validate_unique_ids(test_cases):

        ids = [case["id"] for case in test_cases]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate evaluation question IDs found.")

    @staticmethod
    def get_summary(test_cases):

        return {
            "total_questions": len(test_cases),
            "categories": sorted({
                case["category"] for case in test_cases
            }),
            "difficulties": sorted({
                case["difficulty"] for case in test_cases
            })
        }


   
    @staticmethod
    def validate_chunk_ids(test_cases, vector_store):
        """
        Validate chunk existence and source-document consistency.
        """

        referenced_ids = set()
        invalid_cases = []

        # Check that every question has relevant chunk IDs.
        for case in test_cases:
            chunk_ids = case.get("relevant_chunk_ids", [])

            if not chunk_ids:
                invalid_cases.append(
                    f"{case['id']}: No relevant chunk IDs."
                )
                continue

            referenced_ids.update(chunk_ids)

        if invalid_cases:
            raise ValueError(
                "Invalid evaluation cases:\n"
                + "\n".join(invalid_cases)
            )

        # Retrieve chunk IDs and their metadata from ChromaDB.
        result = vector_store.get(
            ids=list(referenced_ids),
            include=["metadatas"]
        )

        existing_ids = set(result["ids"])
        missing_ids = referenced_ids - existing_ids

        if missing_ids:
            raise ValueError(
                f"Missing chunk IDs: {sorted(missing_ids)}"
            )

        # Build a mapping of chunk ID -> source document.
        chunk_sources = {
            chunk_id: metadata.get("source")
            for chunk_id, metadata in zip(
                result["ids"],
                result["metadatas"]
            )
        }

        # Verify that chunks belong to the expected source.
        source_errors = []

        for case in test_cases:
            expected_source = case["source"]

            for chunk_id in case["relevant_chunk_ids"]:
                actual_source = chunk_sources.get(chunk_id)

                if actual_source != expected_source:
                    source_errors.append(
                        f"{case['id']}: Chunk {chunk_id} "
                        f"belongs to {actual_source}, "
                        f"expected {expected_source}."
                    )

        if source_errors:
            raise ValueError(
                "Source validation failed:\n"
                + "\n".join(source_errors)
            )

        print(
            f"[SUCCESS] Validated {len(referenced_ids)} "
            "chunk IDs and their source documents."
        )
