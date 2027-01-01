from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.api import documents
from backend.app.memory import ChatMemory


class FakeIngestion:
    def __init__(self, documents=None):
        self.folder_id = None
        self.documents = documents or []
        self.indexed_files = []

    def list_documents(self):
        return self.documents

    def index_document(self, file_path, document_id, origin, folder_id, progress_callback=None):
        self.folder_id = folder_id
        self.indexed_files.append(Path(file_path).name)
        return {
            "document_id": document_id,
            "source": Path(file_path).name,
            "chunks": 1,
        }


def _client(tmp_path, ingestion):
    app = FastAPI()
    memory = ChatMemory(tmp_path / "chat_history.db")
    user = memory.create_first_admin(
        "Test Admin",
        "upload-admin@example.com",
        "password-hash",
    )
    app.state.chat_memory = memory
    app.state.ingestion = ingestion

    @app.middleware("http")
    async def set_current_user(request, call_next):
        request.state.current_user = user
        return await call_next(request)

    app.include_router(documents.router)
    return TestClient(app), memory, user["user_id"]


def test_upload_passes_multipart_folder_id_to_indexer(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(documents, "UPLOAD_DIR", upload_dir)

    ingestion = FakeIngestion()
    client, memory, owner_user_id = _client(tmp_path, ingestion)
    folder_id = memory.create_folder(
        "Study",
        owner_user_id=owner_user_id,
    )

    with client:
        response = client.post(
            "/api/documents/upload",
            files={"file": ("notes.txt", b"study notes", "text/plain")},
            data={"folder_id": folder_id},
        )

    assert response.status_code == 200
    assert ingestion.folder_id == folder_id


def test_upload_rejects_duplicate_filename_in_same_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "uploads")

    ingestion = FakeIngestion(
        documents=[
            {
                "document_id": "existing-notes",
                "source": "notes.txt",
                "folder_id": "study-folder-id",
            }
        ]
    )
    client, memory, owner_user_id = _client(tmp_path, ingestion)
    folder_id = memory.create_folder(
        "Study",
        owner_user_id=owner_user_id,
    )
    ingestion.documents[0]["folder_id"] = folder_id

    with client:
        response = client.post(
            "/api/documents/upload",
            files={"file": ("NOTES.txt", b"duplicate notes", "text/plain")},
            data={"folder_id": folder_id},
        )

    assert response.status_code == 409
    assert response.json()["detail"] == '"NOTES.txt" already exists in this folder.'
    assert ingestion.indexed_files == []
    assert list((tmp_path / "uploads").glob("*")) == []


def test_upload_allows_same_filename_in_another_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "uploads")

    ingestion = FakeIngestion(
        documents=[
            {
                "document_id": "existing-notes",
                "source": "notes.txt",
                "folder_id": "another-folder-id",
            }
        ]
    )
    client, memory, owner_user_id = _client(tmp_path, ingestion)
    folder_id = memory.create_folder(
        "Study",
        owner_user_id=owner_user_id,
    )

    with client:
        response = client.post(
            "/api/documents/upload",
            files={"file": ("notes.txt", b"notes for study folder", "text/plain")},
            data={"folder_id": folder_id},
        )

    assert response.status_code == 200
    assert ingestion.indexed_files == ["notes.txt"]
