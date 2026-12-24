from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.api import documents
from backend.app.memory import ChatMemory


class FakeVectorStore:
    def __init__(self, result):
        self.result = result

    def get(self, where, include):
        assert where == {"source": "archive.txt"}
        assert include == ["documents", "metadatas"]
        return self.result


class FakeIngestion:
    def __init__(self, documents=None, extracted=None, vector_result=None):
        self.documents = documents or []
        self.extracted = extracted or []
        self.vector_store = FakeVectorStore(vector_result or {})

    def list_documents(self):
        return self.documents

    def extract_document(self, file_path):
        assert Path(file_path).is_file()
        return self.extracted


def _client(ingestion, tmp_path):
    app = FastAPI()
    memory = ChatMemory(tmp_path / "chat_history.db")
    user = memory.create_first_admin(
        "Test Admin",
        "preview-admin@example.com",
        "password-hash",
    )
    app.state.chat_memory = memory
    app.state.ingestion = ingestion

    @app.middleware("http")
    async def set_current_user(request, call_next):
        request.state.current_user = user
        return await call_next(request)

    app.include_router(documents.router)
    return TestClient(app)


def test_preview_returns_extracted_pages_for_uploaded_document(
    tmp_path,
    monkeypatch,
):
    document_id = "document-123"
    upload_dir = tmp_path / "uploads"
    file_path = upload_dir / document_id / "manual.pdf"
    file_path.parent.mkdir(parents=True)
    file_path.write_bytes(b"pdf placeholder")
    monkeypatch.setattr(documents, "UPLOAD_DIR", upload_dir)

    ingestion = FakeIngestion(
        documents=[
            {
                "document_id": document_id,
                "source": "manual.pdf",
                "file_type": ".pdf",
            }
        ],
        extracted=[
            SimpleNamespace(
                metadata={"page": 1},
                page_content="First page content",
            ),
            SimpleNamespace(
                metadata={"page": 2},
                page_content="Second page content",
            ),
        ],
    )

    with _client(ingestion, tmp_path) as client:
        response = client.get(f"/api/documents/{document_id}/preview")

    assert response.status_code == 200
    assert response.json()["pages"] == [
        {"page": 1, "content": "First page content"},
        {"page": 2, "content": "Second page content"},
    ]
    assert response.json()["truncated"] is False


def test_preview_returns_404_for_unknown_document(tmp_path):
    with _client(FakeIngestion(), tmp_path) as client:
        response = client.get("/api/documents/missing/preview")

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."


def test_preview_uses_ordered_vector_chunks_for_legacy_document(tmp_path):
    ingestion = FakeIngestion(
        documents=[
            {
                "document_id": "legacy:archive.txt",
                "source": "archive.txt",
                "file_type": ".txt",
            }
        ],
        vector_result={
            "documents": ["world", "Hello"],
            "metadatas": [
                {"chunk_index": 1},
                {"chunk_index": 0},
            ],
        },
    )

    with _client(ingestion, tmp_path) as client:
        response = client.get("/api/documents/legacy%3Aarchive.txt/preview")

    assert response.status_code == 200
    assert response.json()["pages"] == [
        {"page": None, "content": "Hello\n\nworld"}
    ]


def test_preview_truncates_long_content(tmp_path, monkeypatch):
    document_id = "document-456"
    upload_dir = tmp_path / "uploads"
    file_path = upload_dir / document_id / "notes.txt"
    file_path.parent.mkdir(parents=True)
    file_path.write_text("abcdefgh", encoding="utf-8")
    monkeypatch.setattr(documents, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(documents, "MAX_PREVIEW_CHARACTERS", 5)

    ingestion = FakeIngestion(
        documents=[
            {
                "document_id": document_id,
                "source": "notes.txt",
                "file_type": ".txt",
            }
        ],
        extracted=[
            SimpleNamespace(metadata={}, page_content="abcdefgh")
        ],
    )

    with _client(ingestion, tmp_path) as client:
        response = client.get(f"/api/documents/{document_id}/preview")

    assert response.status_code == 200
    assert response.json()["pages"] == [{"page": None, "content": "abcde"}]
    assert response.json()["truncated"] is True
