from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.api import documents as documents_api
from backend.app.api.documents import router as documents_router
from backend.app.memory import ChatMemory


class FakeIngestion:
    def __init__(self, documents=None):
        self.documents = documents or []
        self.deleted_document_ids = []

    def list_documents(self):
        return list(self.documents)

    def delete_document(self, document_id):
        self.deleted_document_ids.append(document_id)
        self.documents = [
            document
            for document in self.documents
            if document["document_id"] != document_id
        ]
        return {"document_id": document_id, "deleted_chunks": 1}


def _client(tmp_path, ingestion=None):
    app = FastAPI()
    memory = ChatMemory(tmp_path / "chat_history.db")
    user = memory.create_first_admin(
        "Test Admin",
        "folder-admin@example.com",
        "password-hash",
    )
    app.state.chat_memory = memory
    app.state.ingestion = ingestion or FakeIngestion()

    @app.middleware("http")
    async def set_current_user(request, call_next):
        request.state.current_user = user
        return await call_next(request)

    app.include_router(documents_router)
    return TestClient(app)


def test_create_folder_rejects_duplicate_name_case_insensitively(tmp_path):
    with _client(tmp_path) as client:
        created = client.post("/api/folders", json={"folder_name": "Projects"})
        duplicate = client.post(
            "/api/folders",
            json={"folder_name": "  projects  "},
        )

    assert created.status_code == 200
    assert created.json()["folder_name"] == "Projects"
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"] == "A folder with this name already exists."


def test_rename_folder_rejects_an_existing_name(tmp_path):
    with _client(tmp_path) as client:
        existing = client.post("/api/folders", json={"folder_name": "Projects"})
        target = client.post("/api/folders", json={"folder_name": "Research"})

        response = client.put(
            f"/api/folders/{target.json()['folder_id']}",
            json={"folder_name": " projects "},
        )
        folders = client.get("/api/folders").json()["folders"]

    assert response.status_code == 409
    assert {folder["folder_name"] for folder in folders} == {"Projects", "Research"}


def test_delete_folder_deletes_its_documents_and_uploaded_files(
    tmp_path,
    monkeypatch,
):
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(documents_api, "UPLOAD_DIR", upload_dir)
    ingestion = FakeIngestion(
        [
            {
                "document_id": "project-doc",
                "source": "project.txt",
                "folder_id": "project-folder",
            },
            {
                "document_id": "other-doc",
                "source": "other.txt",
                "folder_id": "other-folder",
            },
        ]
    )
    document_directory = upload_dir / "project-doc"
    document_directory.mkdir(parents=True)
    (document_directory / "project.txt").write_text("project content")

    with _client(tmp_path, ingestion) as client:
        project = client.post(
            "/api/folders",
            json={"folder_name": "Projects"},
        ).json()
        child = client.post(
            "/api/folders",
            json={
                "folder_name": "Child",
                "parent_folder_id": project["folder_id"],
            },
        ).json()
        other = client.post(
            "/api/folders",
            json={"folder_name": "Other"},
        ).json()
        ingestion.documents[0]["folder_id"] = project["folder_id"]
        ingestion.documents[1]["folder_id"] = other["folder_id"]

        response = client.delete(f"/api/folders/{project['folder_id']}")
        remaining_folders = client.get("/api/folders").json()["folders"]

    assert response.status_code == 200
    assert response.json()["documents_deleted"] == 1
    assert ingestion.deleted_document_ids == ["project-doc"]
    assert ingestion.documents == [
        {
            "document_id": "other-doc",
            "source": "other.txt",
            "folder_id": other["folder_id"],
        }
    ]
    assert not document_directory.exists()
    assert {folder["folder_id"] for folder in remaining_folders} == {
        child["folder_id"],
        other["folder_id"],
    }
    assert next(
        folder
        for folder in remaining_folders
        if folder["folder_id"] == child["folder_id"]
    )["parent_folder_id"] is None
