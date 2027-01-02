import asyncio
import logging
import shutil
import uuid
from pathlib import Path
from threading import Lock

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from backend.app.api.chat import _get_memory
from backend.app.document_access import get_owned_documents

router = APIRouter(prefix="/api")

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("uploads")

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".docx",
}

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB
MAX_PREVIEW_CHARACTERS = 100_000

# ---------------------------------------------------------------------------
# Upload status tracking (in-memory, survives within a single backend process)
# ---------------------------------------------------------------------------

_upload_status_store: dict[str, dict] = {}
_upload_status_lock = Lock()

# In-memory cache for document preview results to avoid re-extracting
# (and re-parsing PDFs etc.) on every preview open.
_preview_cache: dict[str, dict] = {}
_preview_cache_lock = Lock()


def _set_upload_status(upload_id: str, **fields) -> None:
    with _upload_status_lock:
        entry = _upload_status_store.get(upload_id, {})
        entry.update(fields)
        entry["upload_id"] = upload_id
        _upload_status_store[upload_id] = entry


def _get_upload_status(upload_id: str) -> dict | None:
    with _upload_status_lock:
        entry = _upload_status_store.get(upload_id)
        return dict(entry) if entry is not None else None


def _legacy_document_pages(ingestion, source: str) -> list[dict]:
    result = ingestion.vector_store.get(
        where={"source": source},
        include=["documents", "metadatas"],
    )
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    chunks = sorted(
        (
            (
                metadata.get("chunk_index", index),
                index,
                metadata.get("page"),
                content,
            )
            for index, (content, metadata) in enumerate(zip(documents, metadatas))
            if content and metadata
        ),
        key=lambda item: (item[0], item[1]),
    )

    pages = {}
    for _, _, page_number, content in chunks:
        pages.setdefault(page_number, []).append(content)

    return [
        {
            "page": page_number,
            "content": "\n\n".join(contents),
        }
        for page_number, contents in pages.items()
    ]


def _limit_preview_pages(pages: list[dict]) -> tuple[list[dict], bool]:
    remaining = MAX_PREVIEW_CHARACTERS
    preview_pages = []
    truncated = False

    for page in pages:
        content = page["content"]
        preview_content = content[:remaining]
        if preview_content:
            preview_pages.append(
                {
                    "page": page.get("page"),
                    "content": preview_content,
                }
            )
        remaining -= len(preview_content)

        if len(preview_content) < len(content):
            truncated = True
            break

    return preview_pages, truncated


async def _delete_document_data(ingestion, document_id: str) -> dict:
    result = await run_in_threadpool(
        ingestion.delete_document,
        document_id,
    )

    if not document_id.startswith("legacy:"):
        document_directory = UPLOAD_DIR / document_id
        if document_directory.exists():
            await run_in_threadpool(shutil.rmtree, document_directory)

    return result


def _owner_user_id(request: Request) -> str:
    return request.state.current_user["user_id"]


async def _list_owned_documents(request: Request) -> list[dict]:
    ingestion = getattr(request.app.state, "ingestion", None)
    if ingestion is None:
        raise HTTPException(
            status_code=503,
            detail="Document ingestion service not initialized. Please wait and try again.",
        )
    return await get_owned_documents(
        ingestion,
        _get_memory(request),
        _owner_user_id(request),
    )


async def _delete_owned_document(
    ingestion,
    memory,
    document_id: str,
    owner_user_id: str,
) -> dict:
    result = await _delete_document_data(ingestion, document_id)
    await run_in_threadpool(
        memory.remove_document_owner,
        document_id,
        owner_user_id,
    )
    return result


@router.get("/documents")
async def list_documents(request: Request):
    documents = await _list_owned_documents(request)

    return {
        "total": len(documents),
        "documents": documents,
    }


@router.get("/documents/{document_id}/preview")
async def preview_document(document_id: str, request: Request):
    ingestion = getattr(request.app.state, "ingestion", None)
    if ingestion is None:
        raise HTTPException(
            status_code=503,
            detail="Document ingestion service not initialized. Please wait and try again.",
        )

    # Return cached preview if available (avoids re-parsing PDFs etc.).
    with _preview_cache_lock:
        cached = _preview_cache.get(document_id)
    if cached is not None:
        return cached

    documents = await _list_owned_documents(request)
    document = next(
        (item for item in documents if item.get("document_id") == document_id),
        None,
    )
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    source = str(document.get("source") or "")
    if not source:
        raise HTTPException(
            status_code=404,
            detail="Document preview is unavailable.",
        )

    if document_id.startswith("legacy:"):
        pages = await run_in_threadpool(
            _legacy_document_pages,
            ingestion,
            source,
        )
    else:
        if Path(document_id).name != document_id or document_id in {".", ".."}:
            raise HTTPException(
                status_code=404,
                detail="Invalid document identifier.",
            )

        upload_root = UPLOAD_DIR.resolve()
        document_directory = (upload_root / document_id).resolve()
        filename = Path(source).name
        file_path = (document_directory / filename).resolve()

        if (
            document_directory.parent != upload_root
            or file_path.parent != document_directory
            or not file_path.is_file()
        ):
            raise HTTPException(
                status_code=404,
                detail="The original document file is unavailable.",
            )

        try:
            extracted_documents = await run_in_threadpool(
                ingestion.extract_document,
                file_path,
            )
        except Exception as exc:
            logger.exception(
                "Document preview extraction failed for %s.",
                document_id,
            )
            raise HTTPException(
                status_code=422,
                detail="Unable to preview this document.",
            ) from exc

        pages = [
            {
                "page": extracted.metadata.get("page"),
                "content": extracted.page_content,
            }
            for extracted in extracted_documents
        ]

    if not pages:
        raise HTTPException(
            status_code=422,
            detail="This document has no previewable text.",
        )

    preview_pages, truncated = _limit_preview_pages(pages)
    result = {
        "document_id": document_id,
        "source": source,
        "file_type": document.get("file_type"),
        "pages": preview_pages,
        "truncated": truncated,
    }

    # Cache the preview result for subsequent opens.
    with _preview_cache_lock:
        _preview_cache[document_id] = result

    return result


@router.get("/documents/{document_id}/file")
async def serve_document_file(document_id: str, request: Request):
    """Serve the original uploaded document file (e.g. PDF bytes) for inline viewing.

    Only the document owner can access the file.
    """
    ingestion = getattr(request.app.state, "ingestion", None)
    if ingestion is None:
        raise HTTPException(
            status_code=503,
            detail="Document ingestion service not initialized. Please wait and try again.",
        )

    documents = await _list_owned_documents(request)
    document = next(
        (item for item in documents if item.get("document_id") == document_id),
        None,
    )
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    source = str(document.get("source") or "")
    if not source:
        raise HTTPException(
            status_code=404,
            detail="The original document file is unavailable.",
        )

    if document_id.startswith("legacy:"):
        raise HTTPException(
            status_code=404,
            detail="File download is not available for legacy documents.",
        )

    if Path(document_id).name != document_id or document_id in {".", ".."}:
        raise HTTPException(
            status_code=404,
            detail="Invalid document identifier.",
        )

    upload_root = UPLOAD_DIR.resolve()
    document_directory = (upload_root / document_id).resolve()
    filename = Path(source).name
    file_path = (document_directory / filename).resolve()

    if (
        document_directory.parent != upload_root
        or file_path.parent != document_directory
        or not file_path.is_file()
    ):
        raise HTTPException(
            status_code=404,
            detail="The original document file is unavailable.",
        )

    extension = Path(filename).suffix.lower()
    media_type = {
        ".pdf": "application/pdf",
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }.get(extension, "application/octet-stream")

    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=filename,
        headers={
            "Content-Disposition": f'inline; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/documents/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    folder_id: str | None = Form(None),
):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    # Remove any directory components from the filename.
    filename = Path(file.filename).name
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type.",
        )

    ingestion = getattr(request.app.state, "ingestion", None)
    if ingestion is None:
        raise HTTPException(
            status_code=503,
            detail="Document ingestion service not initialized. Please wait and try again.",
        )
    memory = _get_memory(request)
    owner_user_id = _owner_user_id(request)
    documents = await _list_owned_documents(request)
    # Treat empty string as "no folder" for client-side compatibility.
    effective_folder_id = folder_id or None
    if effective_folder_id is not None:
        folders = await run_in_threadpool(memory.get_folders, owner_user_id)
        if not any(folder["folder_id"] == effective_folder_id for folder in folders):
            raise HTTPException(status_code=404, detail="Folder not found.")
    duplicate = any(
        document.get("folder_id") == effective_folder_id
        and Path(str(document.get("source") or "")).name.casefold()
        == filename.casefold()
        for document in documents
    )
    if duplicate:
        raise HTTPException(
            status_code=409,
            detail=f'"{filename}" already exists in this folder.',
        )

    document_id = str(uuid.uuid4())
    upload_id = str(uuid.uuid4())

    document_directory = UPLOAD_DIR / document_id
    document_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_path = document_directory / filename

    total_size = 0
    ownership_added = False

    try:
        # Save the upload in chunks to enforce the size limit.
        with file_path.open("wb") as destination:
            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 20 MB limit.",
                    )

                destination.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        await run_in_threadpool(
            memory.add_document_owner,
            document_id,
            owner_user_id,
        )
        ownership_added = True

        # Initialize upload status and start indexing in the background.
        _set_upload_status(
            upload_id,
            status="received",
            progress=0,
            filename=filename,
            document_id=document_id,
            chunks=0,
            total_chunks=0,
            error=None,
        )

        asyncio.create_task(
            _index_document_background(
                upload_id=upload_id,
                ingestion=ingestion,
                memory=memory,
                document_id=document_id,
                owner_user_id=owner_user_id,
                folder_id=effective_folder_id,
                file_path=file_path,
            )
        )

        return {
            "upload_id": upload_id,
            "document_id": document_id,
            "status": "received",
            "message": "File received. Indexing in the background.",
        }

    except HTTPException:
        if ownership_added:
            await run_in_threadpool(
                memory.remove_document_owner,
                document_id,
                owner_user_id,
            )
        shutil.rmtree(
            document_directory,
            ignore_errors=True,
        )
        raise

    except Exception as exc:
        logger.exception("Document upload failed.")

        if ownership_added:
            await run_in_threadpool(
                memory.remove_document_owner,
                document_id,
                owner_user_id,
            )
        shutil.rmtree(
            document_directory,
            ignore_errors=True,
        )

        raise HTTPException(
            status_code=500,
            detail="Document upload failed.",
        ) from exc

    finally:
        await file.close()


async def _index_document_background(
    upload_id: str,
    ingestion,
    memory,
    document_id: str,
    owner_user_id: str,
    folder_id: str | None,
    file_path: Path,
):
    """Background task to embed and index an uploaded document.

    Runs the slow embedding step outside the request/response cycle so the
    client gets an immediate response and can poll /status for progress.
    """

    try:

        def progress_callback(progress: int, chunks_done: int, total_chunks: int):
            _set_upload_status(
                upload_id,
                status="indexing",
                progress=progress,
                chunks=chunks_done,
                total_chunks=total_chunks,
            )

        if hasattr(ingestion, "index_document_with_parents"):
            result = await run_in_threadpool(
                ingestion.index_document_with_parents,
                file_path,
                document_id,
                "upload",
                folder_id,
                2400,  # parent_chunk_size
                progress_callback,
            )
        else:
            result = await run_in_threadpool(
                ingestion.index_document,
                file_path,
                document_id,
                "upload",
                folder_id,
                progress_callback,
            )

        _set_upload_status(
            upload_id,
            status="completed",
            progress=100,
            chunks=result.get("chunks", 0),
            total_chunks=result.get("chunks", 0),
            document_id=document_id,
            error=None,
        )

    except Exception as exc:
        logger.exception(
            "Background indexing failed for upload %s.",
            upload_id,
        )
        _set_upload_status(
            upload_id,
            status="failed",
            error=str(exc),
        )
        # Clean up ownership and files on failure.
        try:
            await run_in_threadpool(
                memory.remove_document_owner,
                document_id,
                owner_user_id,
            )
        except Exception:  # noqa: S110, BLE001
            pass
        try:
            shutil.rmtree(Path(file_path).parent, ignore_errors=True)
        except Exception:  # noqa: S110, BLE001
            pass


@router.get("/documents/upload/{upload_id}/status")
async def upload_status(upload_id: str):
    """Return the indexing status of an in-progress upload."""

    status = _get_upload_status(upload_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Upload not found.")
    return status


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    request: Request,
):

    ingestion = getattr(request.app.state, "ingestion", None)
    if ingestion is None:
        raise HTTPException(
            status_code=503,
            detail="Document ingestion service not initialized. Please wait and try again.",
        )
    memory = _get_memory(request)
    owner_user_id = _owner_user_id(request)
    documents = await _list_owned_documents(request)
    if not any(document.get("document_id") == document_id for document in documents):
        raise HTTPException(status_code=404, detail="Document not found.")

    try:
        result = await _delete_owned_document(
            ingestion,
            memory,
            document_id,
            owner_user_id,
        )
        # Invalidate preview cache for the deleted document.
        with _preview_cache_lock:
            _preview_cache.pop(document_id, None)

        if document_id.startswith("legacy:"):
            return {
                "message": "Legacy document chunks deleted.",
                **result,
            }

        return {
            "message": "Document deleted successfully.",
            **result,
        }

    except Exception as exc:
        logger.exception("Document deletion failed.")

        raise HTTPException(
            status_code=500,
            detail="Document deletion failed.",
        ) from exc


# ------------------------------------------------------------------
# Folder Management
# ------------------------------------------------------------------


@router.get("/folders")
async def list_folders(request: Request):
    """List all document folders."""
    memory = _get_memory(request)
    await _list_owned_documents(request)
    folders = await run_in_threadpool(
        memory.get_folders,
        _owner_user_id(request),
    )
    return {
        "folders": folders,
        "count": len(folders),
    }


@router.get("/folders/tree")
async def list_folders_tree(request: Request):
    """Get folders as a nested tree structure."""
    memory = _get_memory(request)
    await _list_owned_documents(request)
    folders = await run_in_threadpool(
        memory.get_folders_tree,
        _owner_user_id(request),
    )
    return {
        "folders": folders,
        "count": len(folders),
    }


@router.post("/folders")
async def create_folder(request: Request):
    """Create a new document folder."""
    memory = _get_memory(request)
    await _list_owned_documents(request)
    owner_user_id = _owner_user_id(request)
    body = await request.json()

    folder_name = body.get("folder_name")
    parent_folder_id = body.get("parent_folder_id")
    color = body.get("color", "#3b82f6")

    if not isinstance(folder_name, str) or not folder_name.strip():
        raise HTTPException(
            status_code=400,
            detail="folder_name must be a non-empty string.",
        )
    folder_name = folder_name.strip()

    try:
        folder_id = await run_in_threadpool(
            memory.create_folder,
            folder_name,
            parent_folder_id,
            color,
            owner_user_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return {
        "folder_id": folder_id,
        "folder_name": folder_name,
        "parent_folder_id": parent_folder_id,
        "color": color,
        "message": "Folder created successfully.",
    }


@router.put("/folders/{folder_id}")
async def update_folder(request: Request, folder_id: str):
    """Update a folder's name, parent, or color."""
    memory = _get_memory(request)
    await _list_owned_documents(request)
    owner_user_id = _owner_user_id(request)
    body = await request.json()

    folder_name = body.get("folder_name")
    parent_folder_id = body.get("parent_folder_id")
    color = body.get("color")

    if folder_name is not None:
        if not isinstance(folder_name, str) or not folder_name.strip():
            raise HTTPException(
                status_code=400,
                detail="folder_name must be a non-empty string.",
            )
        folder_name = folder_name.strip()

    if folder_name is None and parent_folder_id is None and color is None:
        raise HTTPException(
            status_code=400,
            detail="At least one field (folder_name, parent_folder_id, or color) is required.",
        )

    try:
        success = await run_in_threadpool(
            memory.update_folder,
            folder_id,
            folder_name,
            parent_folder_id,
            color,
            owner_user_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if not success:
        raise HTTPException(
            status_code=404,
            detail="Folder not found.",
        )

    return {
        "folder_id": folder_id,
        "message": "Folder updated successfully.",
    }


@router.delete("/folders/{folder_id}")
async def delete_folder(request: Request, folder_id: str):
    """Delete a folder and its directly contained indexed documents."""
    memory = _get_memory(request)
    ingestion = getattr(request.app.state, "ingestion", None)
    if ingestion is None:
        raise HTTPException(
            status_code=503,
            detail="Document ingestion service not initialized. Please wait and try again.",
        )
    owner_user_id = _owner_user_id(request)
    documents = await _list_owned_documents(request)
    folders = await run_in_threadpool(memory.get_folders, owner_user_id)
    if not any(folder["folder_id"] == folder_id for folder in folders):
        raise HTTPException(status_code=404, detail="Folder not found.")

    folder_documents = [
        document for document in documents if document.get("folder_id") == folder_id
    ]
    deleted_documents = 0

    try:
        for document in folder_documents:
            await _delete_owned_document(
                ingestion,
                memory,
                document["document_id"],
                owner_user_id,
            )
            deleted_documents += 1

        await run_in_threadpool(
            memory.delete_folder,
            folder_id,
            owner_user_id,
        )
    except Exception as exc:
        logger.exception("Folder deletion failed for %s.", folder_id)
        raise HTTPException(
            status_code=500,
            detail=(
                f"Folder deletion stopped after processing {deleted_documents} "
                f"of {len(folder_documents)} documents. The folder was not removed; "
                "review its remaining contents before retrying."
            ),
        ) from exc

    return {
        "folder_id": folder_id,
        "documents_deleted": deleted_documents,
        "message": "Folder and its documents deleted successfully.",
    }


@router.get("/folders/{folder_id}/documents")
async def get_folder_documents(request: Request, folder_id: str):
    """Get documents in a specific folder."""
    memory = _get_memory(request)
    owner_user_id = _owner_user_id(request)
    documents = await _list_owned_documents(request)
    folders = await run_in_threadpool(memory.get_folders, owner_user_id)
    if not any(folder["folder_id"] == folder_id for folder in folders):
        raise HTTPException(status_code=404, detail="Folder not found.")

    # Filter by folder_id
    folder_documents = [d for d in documents if d.get("folder_id") == folder_id]

    return {
        "folder_id": folder_id,
        "documents": folder_documents,
        "total": len(folder_documents),
    }
