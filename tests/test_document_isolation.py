import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from backend.app.api import chat as chat_api
from backend.app.api import documents
from backend.app.api.chat import _authorized_source_ids
from backend.app.memory import ChatMemory
from backend.app.schemas.chat import ChatRequest
from backend.app.services.ingestion_queue import IngestionQueue
from backend.app.services.rag_agent import retrieve_node
from src.ingestion import DocumentIngestion
from src.rag import RAGApplication


class FakeIngestion:
    def __init__(self):
        self.documents = [
            {
                "document_id": "legacy-document",
                "source": "private.txt",
                "file_type": ".txt",
                "folder_id": None,
            }
        ]
        self.deleted_document_ids = []

    def list_documents(self):
        return list(self.documents)

    def index_document(
        self, file_path, document_id, origin, folder_id, progress_callback=None
    ):
        document = {
            "document_id": document_id,
            "source": Path(file_path).name,
            "file_type": Path(file_path).suffix,
            "folder_id": folder_id,
        }
        self.documents.append(document)
        return {"document_id": document_id, "source": document["source"]}

    def delete_document(self, document_id):
        self.deleted_document_ids.append(document_id)
        self.documents = [
            document
            for document in self.documents
            if document["document_id"] != document_id
        ]
        return {"document_id": document_id}


class FakeVectorStore:
    def __init__(self):
        self.updated_ids = None
        self.updated_metadatas = None
        self._collection = self

    def get(self, include):
        return {
            "ids": ["legacy-chunk", "owned-chunk"],
            "metadatas": [
                {"source": "legacy.txt", "chunk_index": 0},
                {"source": "owned.txt", "document_id": "owned-document"},
            ],
        }

    def update(self, ids, metadatas):
        self.updated_ids = ids
        self.updated_metadatas = metadatas


def _client(tmp_path, monkeypatch):
    memory = ChatMemory(tmp_path / "chat_history.db")
    admin = memory.create_first_admin(
        "Admin",
        "isolation-admin@example.com",
        "password-hash",
    )
    second_user = memory.create_user(
        "Second User",
        "second-user@example.com",
        "user",
        "password-hash",
    )
    ingestion = FakeIngestion()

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
    app.state.rag_service = object()

    @app.middleware("http")
    async def set_current_user(request, call_next):
        user_id = request.headers.get("x-user-id", admin["user_id"])
        request.state.current_user = memory.get_user(user_id)
        return await call_next(request)

    app.include_router(documents.router)
    app.include_router(chat_api.router)
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "uploads")
    return TestClient(app), app, memory, ingestion, admin, second_user


def _wait_for_upload(client, upload_id, headers=None):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(
            f"/api/documents/upload/{upload_id}/status",
            headers=headers,
        )
        assert response.status_code == 200
        status = response.json()
        if status["status"] in {"completed", "failed"}:
            return status
        time.sleep(0.01)
    raise AssertionError("Upload job did not finish within 5 seconds.")


def test_documents_and_folders_are_scoped_to_account(tmp_path, monkeypatch):
    client, _app, memory, ingestion, admin, second_user = _client(
        tmp_path,
        monkeypatch,
    )
    admin_headers = {"x-user-id": admin["user_id"]}
    second_headers = {"x-user-id": second_user["user_id"]}

    with client:
        legacy_documents = client.get(
            "/api/documents",
            headers=admin_headers,
        ).json()["documents"]
        private_folder = client.post(
            "/api/folders",
            headers=admin_headers,
            json={"folder_name": "Private"},
        ).json()

        assert [doc["document_id"] for doc in legacy_documents] == ["legacy-document"]
        assert (
            client.get(
                "/api/documents",
                headers=second_headers,
            ).json()["documents"]
            == []
        )
        assert (
            client.get(
                "/api/folders",
                headers=second_headers,
            ).json()["folders"]
            == []
        )
        assert (
            client.get(
                "/api/documents/legacy-document/preview",
                headers=second_headers,
            ).status_code
            == 404
        )
        assert (
            client.delete(
                "/api/documents/legacy-document",
                headers=second_headers,
            ).status_code
            == 404
        )
        assert (
            client.delete(
                f"/api/folders/{private_folder['folder_id']}",
                headers=second_headers,
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/folders",
                headers=second_headers,
                json={
                    "folder_name": "Child",
                    "parent_folder_id": private_folder["folder_id"],
                },
            ).status_code
            == 409
        )
        assert (
            client.post(
                "/api/documents/upload",
                headers=second_headers,
                files={"file": ("notes.txt", b"private upload", "text/plain")},
                data={"folder_id": private_folder["folder_id"]},
            ).status_code
            == 404
        )
        assert (
            client.get(
                f"/api/folders/{private_folder['folder_id']}/documents",
                headers=second_headers,
            ).status_code
            == 404
        )

        second_folder = client.post(
            "/api/folders",
            headers=second_headers,
            json={"folder_name": "Private"},
        )
        assert second_folder.status_code == 200
        assert (
            client.put(
                f"/api/folders/{private_folder['folder_id']}",
                headers=second_headers,
                json={"folder_name": "Changed"},
            ).status_code
            == 404
        )

    assert ingestion.deleted_document_ids == []
    assert memory.get_folders(admin["user_id"])[0]["folder_name"] == "Private"
    assert memory.get_folders(second_user["user_id"])[0]["folder_name"] == "Private"


def test_upload_and_chat_retrieval_cannot_cross_account_boundaries(
    tmp_path,
    monkeypatch,
):
    client, app, memory, _ingestion, admin, second_user = _client(
        tmp_path,
        monkeypatch,
    )
    second_headers = {"x-user-id": second_user["user_id"]}
    second_folder = memory.create_folder(
        "Second user folder",
        owner_user_id=second_user["user_id"],
    )

    with client:
        upload = client.post(
            "/api/documents/upload",
            headers=second_headers,
            files={"file": ("notes.txt", b"second user content", "text/plain")},
            data={"folder_id": second_folder},
        )
        assert upload.status_code == 200
        status = _wait_for_upload(
            client,
            upload.json()["upload_id"],
            headers=second_headers,
        )
        assert status["status"] == "completed"

        second_documents = client.get(
            "/api/documents",
            headers=second_headers,
        ).json()["documents"]
        admin_documents = client.get(
            "/api/documents",
            headers={"x-user-id": admin["user_id"]},
        ).json()["documents"]
        unauthorized_chat = client.post(
            "/api/chat",
            headers=second_headers,
            json={
                "message": "Read the other user's document",
                "source_ids": ["legacy-document"],
            },
        )

    uploaded_id = upload.json()["document_id"]
    assert [doc["document_id"] for doc in second_documents] == [uploaded_id]
    assert [doc["document_id"] for doc in admin_documents] == ["legacy-document"]

    assert unauthorized_chat.status_code == 403
    assert memory.list_sessions(second_user["user_id"]) == []

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/chat",
            "headers": [],
            "app": app,
        }
    )
    chat_request = ChatRequest(
        message="What is in this document?",
        source_ids=["legacy-document"],
    )
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            _authorized_source_ids(
                memory,
                chat_request,
                request,
                second_user["user_id"],
            )
        )
    assert error.value.status_code == 403

    owned_request = ChatRequest(message="Use my document")
    assert asyncio.run(
        _authorized_source_ids(
            memory,
            owned_request,
            request,
            second_user["user_id"],
        )
    ) == [uploaded_id]

    empty_user_request = ChatRequest(message="No documents")
    assert (
        asyncio.run(
            _authorized_source_ids(
                memory,
                empty_user_request,
                request,
                "user-with-no-documents",
            )
        )
        == []
    )


def test_evaluation_metrics_are_scoped_to_chat_owner(tmp_path):
    memory = ChatMemory(tmp_path / "chat_history.db")
    admin = memory.create_first_admin(
        "Admin",
        "metrics-admin@example.com",
        "password-hash",
    )
    second_user = memory.create_user(
        "Second User",
        "metrics-user@example.com",
        "user",
        "password-hash",
    )

    owned_message_ids = []
    for user, source in (
        (admin, "admin-document.txt"),
        (second_user, "second-user-document.txt"),
    ):
        session_id = f"session-{user['user_id']}"
        memory.create_session(
            session_id,
            owner_user_id=user["user_id"],
        )
        message_id = memory.add_message(
            session_id,
            "assistant",
            "answer",
        )
        memory.save_evaluation(
            message_id,
            faithfulness=0.9,
            source=source,
        )
        memory.save_snapshot(
            "per_message",
            "faithfulness",
            0.9,
            1,
            user["user_id"],
        )
        owned_message_ids.append((user["user_id"], message_id, source))

    for owner_user_id, message_id, source in owned_message_ids:
        assert [
            evaluation["message_id"]
            for evaluation in memory.get_all_evaluations(owner_user_id)
        ] == [message_id]
        assert [
            evaluation["source"]
            for evaluation in memory.get_evaluations_by_source(owner_user_id)
        ] == [source]
        assert [
            snapshot["metric_name"]
            for snapshot in memory.get_snapshots(owner_user_id=owner_user_id)
        ] == ["faithfulness"]


def test_empty_document_scope_does_not_fall_back_to_global_retrieval():
    rag_application = object.__new__(RAGApplication)
    rag_application.last_results = [{"source": "other-user-document.txt"}]

    documents, _ = rag_application.retrieve(
        "question",
        source_ids=[],
    )
    assert documents == []
    assert rag_application.last_results == []

    class RetrievalMustNotRun:
        def __getattr__(self, _name):
            raise AssertionError("Retrieval must not run with an empty scope.")

    state = {
        "question": "question",
        "source_ids": [],
        "trace": [],
    }
    result = retrieve_node(state, RetrievalMustNotRun())
    assert result["retrieved_documents"] == []


def test_legacy_chunks_get_document_ids_before_scoped_retrieval():
    ingestion = object.__new__(DocumentIngestion)
    vector_store = FakeVectorStore()
    ingestion.vector_store = vector_store

    ingestion.migrate_legacy_document_ids()

    assert vector_store.updated_ids == ["legacy-chunk"]
    assert vector_store.updated_metadatas == [
        {
            "source": "legacy.txt",
            "chunk_index": 0,
            "document_id": "legacy:legacy.txt",
        }
    ]
