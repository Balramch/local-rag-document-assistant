import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.api import documents
from backend.app.memory import ChatMemory
from backend.app.services.ingestion_queue import IngestionQueue


class FakeIngestion:
    def __init__(self, documents=None):
        self.folder_id = None
        self.documents = documents or []
        self.indexed_files = []

    def list_documents(self):
        return self.documents

    def index_document(
        self, file_path, document_id, origin, folder_id, progress_callback=None
    ):
        self.folder_id = folder_id
        self.indexed_files.append(Path(file_path).name)
        return {
            "document_id": document_id,
            "source": Path(file_path).name,
            "chunks": 1,
        }


def _client(tmp_path, ingestion):
    memory = ChatMemory(tmp_path / "chat_history.db")
    user = memory.create_first_admin(
        "Test Admin",
        "upload-admin@example.com",
        "password-hash",
    )

    @asynccontextmanager
    async def lifespan(app):
        async def process_job(job):
            await documents.process_queued_upload(job, ingestion, memory)

        queue = IngestionQueue(memory, process_job)
        app.state.ingestion_queue = queue
        await queue.start()
        try:
            yield
        finally:
            await queue.stop()

    app = FastAPI(lifespan=lifespan)
    app.state.chat_memory = memory
    app.state.ingestion = ingestion

    @app.middleware("http")
    async def set_current_user(request, call_next):
        request.state.current_user = user
        return await call_next(request)

    app.include_router(documents.router)
    return TestClient(app), memory, user["user_id"]


def _wait_for_upload(client, upload_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/api/documents/upload/{upload_id}/status")
        assert response.status_code == 200
        status = response.json()
        if status["status"] in {"completed", "failed"}:
            return status
        time.sleep(0.01)
    raise AssertionError("Upload job did not finish within 5 seconds.")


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
        status = _wait_for_upload(client, response.json()["upload_id"])

    assert response.status_code == 200
    assert response.json()["status"] == "queued"
    assert ingestion.folder_id == folder_id
    assert status["status"] == "completed"
    assert status["stage"] == "completed"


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


def test_upload_skips_unchanged_duplicate_document(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(documents, "UPLOAD_DIR", upload_dir)

    ingestion = FakeIngestion(
        documents=[
            {
                "document_id": "existing-notes",
                "source": "notes.txt",
                "folder_id": "study-folder-id",
                "chunks": 1,
            }
        ]
    )
    client, memory, owner_user_id = _client(tmp_path, ingestion)
    folder_id = memory.create_folder(
        "Study",
        owner_user_id=owner_user_id,
    )
    ingestion.documents[0]["folder_id"] = folder_id
    memory.add_document_owner("existing-notes", owner_user_id)
    existing_file = upload_dir / "existing-notes" / "notes.txt"
    existing_file.parent.mkdir(parents=True)
    existing_file.write_bytes(b"study notes")

    with client:
        response = client.post(
            "/api/documents/upload",
            files={"file": ("NOTES.txt", b"study notes", "text/plain")},
            data={"folder_id": folder_id},
        )
        status = _wait_for_upload(client, response.json()["upload_id"])

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["document_id"] == "existing-notes"
    assert status["status"] == "completed"
    assert status["stage"] == "unchanged"
    assert status["chunks"] == 1
    assert ingestion.indexed_files == []
    assert len(list(upload_dir.iterdir())) == 1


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
        status = _wait_for_upload(client, response.json()["upload_id"])

    assert response.status_code == 200
    assert status["status"] == "completed"
    assert ingestion.indexed_files == ["notes.txt"]


def test_interrupted_ingestion_jobs_are_requeued_after_restart(tmp_path):
    database_path = tmp_path / "chat_history.db"
    memory = ChatMemory(database_path)
    memory.create_ingestion_job(
        "upload-1",
        "document-1",
        "owner-1",
        None,
        "notes.txt",
        str(tmp_path / "notes.txt"),
    )
    assert memory.claim_ingestion_job("upload-1")["status"] == "processing"

    restarted_memory = ChatMemory(database_path)
    queued_jobs = restarted_memory.requeue_interrupted_ingestion_jobs()

    assert queued_jobs == ["upload-1"]
    status = restarted_memory.get_ingestion_job_status("upload-1", "owner-1")
    assert status["status"] == "queued"
    assert status["stage"] == "queued"
    assert (
        restarted_memory.get_ingestion_job_status("upload-1", "another-owner") is None
    )
