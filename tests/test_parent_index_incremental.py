import hashlib

from langchain_core.documents import Document

from config import AppConfig
from src.ingestion import EMBEDDING_BATCH_SIZE
from src.parent_retrieval import ParentDocumentIndex


class FakeSplitter:
    def split_text(self, text):
        return [text[index : index + 5] for index in range(0, len(text), 5)]


class FakeVectorStore:
    def __init__(self):
        self.records = {}
        self.add_batches = []

    def get(self, where=None, ids=None, include=None):
        if ids is not None:
            selected_ids = [item_id for item_id in ids if item_id in self.records]
        elif where:
            field, value = next(iter(where.items()))
            selected_ids = [
                item_id
                for item_id, document in self.records.items()
                if document.metadata.get(field) == value
            ]
        else:
            selected_ids = list(self.records)

        selected = [self.records[item_id] for item_id in selected_ids]
        return {
            "ids": selected_ids,
            "metadatas": [document.metadata for document in selected],
            "documents": [document.page_content for document in selected],
        }

    def add_documents(self, documents, ids):
        self.add_batches.append(len(documents))
        self.records.update(zip(ids, documents))

    def delete(self, ids):
        for item_id in ids:
            self.records.pop(item_id, None)

    def persist(self):
        return None


class FakeIngestion:
    def __init__(self, content):
        self.vector_store = FakeVectorStore()
        self.splitter = FakeSplitter()
        self.content = content

    def extract_document(self, file_path):
        return [
            Document(
                page_content=self.content,
                metadata={"source": file_path.name, "page": 1},
            )
        ]

    @staticmethod
    def calculate_hash(content):
        return hashlib.sha256(content.encode("utf-8")).hexdigest()


def test_parent_index_batches_embeddings_and_skips_complete_unchanged_index(
    tmp_path,
    monkeypatch,
):
    import src.ingestion

    monkeypatch.setattr(src.ingestion, "EMBEDDING_BATCH_SIZE", 2)
    ingestion = FakeIngestion("abcdefghijklmnopqrst")
    index = ParentDocumentIndex(ingestion)
    file_path = tmp_path / "notes.txt"
    file_path.write_text("test")
    stages = []

    first_result = index.index_document_with_parents(
        file_path,
        document_id="stable-document-id",
        parent_chunk_size=100,
        stage_callback=stages.append,
    )

    assert first_result["status"] == "indexed"
    assert ingestion.vector_store.add_batches == [1, 2, 2]
    assert stages == [
        "extracting",
        "checking_existing",
        "chunking",
        "embedding_parents",
        "embedding_chunks",
        "saving",
    ]

    second_result = index.index_document_with_parents(
        file_path,
        document_id="stable-document-id",
        parent_chunk_size=100,
    )

    assert second_result["status"] == "unchanged"
    assert second_result["chunks"] == 4
    assert ingestion.vector_store.add_batches == [1, 2, 2]


def test_parent_index_repairs_partial_index_for_unchanged_document(
    tmp_path,
    monkeypatch,
):
    import src.ingestion

    monkeypatch.setattr(src.ingestion, "EMBEDDING_BATCH_SIZE", 2)
    ingestion = FakeIngestion("abcdefghijklmnopqrst")
    index = ParentDocumentIndex(ingestion)
    file_path = tmp_path / "notes.txt"
    file_path.write_text("test")

    index.index_document_with_parents(
        file_path,
        document_id="stable-document-id",
        parent_chunk_size=100,
    )
    missing_chunk_id = next(
        item_id
        for item_id, document in ingestion.vector_store.records.items()
        if document.metadata["chunk_type"] == "chunk"
    )
    ingestion.vector_store.delete([missing_chunk_id])

    result = index.index_document_with_parents(
        file_path,
        document_id="stable-document-id",
        parent_chunk_size=100,
    )

    assert result["status"] == "indexed"
    assert len(ingestion.vector_store.records) == 5
    assert ingestion.vector_store.add_batches == [1, 2, 2, 1, 2, 2]


def test_embedding_batch_size_can_be_tuned_from_environment(monkeypatch):
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "12")

    assert AppConfig().embedding_batch_size == 12


def test_default_embedding_batch_size_is_at_least_one():
    assert EMBEDDING_BATCH_SIZE >= 1
