from typing import Any

from starlette.concurrency import run_in_threadpool

from backend.app.memory import ChatMemory


async def _ensure_legacy_ownership(
    ingestion: Any,
    memory: ChatMemory,
    documents: list[dict[str, Any]] | None = None,
) -> None:
    if await run_in_threadpool(memory.document_ownership_migrated):
        return
    if documents is None:
        documents = await run_in_threadpool(ingestion.list_documents)
    if any(
        str(document.get("document_id") or "").startswith("legacy:")
        for document in documents
    ):
        migrate_legacy_document_ids = getattr(
            ingestion,
            "migrate_legacy_document_ids",
            None,
        )
        if migrate_legacy_document_ids is not None:
            await run_in_threadpool(migrate_legacy_document_ids)
    first_admin_user_id = await run_in_threadpool(
        memory.get_first_admin_user_id
    )
    if first_admin_user_id is not None:
        await run_in_threadpool(
            memory.claim_unowned_knowledge,
            first_admin_user_id,
            [
                document["document_id"]
                for document in documents
                if document.get("document_id")
            ],
        )


async def get_owned_documents(
    ingestion: Any,
    memory: ChatMemory,
    owner_user_id: str,
) -> list[dict[str, Any]]:
    documents = await run_in_threadpool(ingestion.list_documents)
    await _ensure_legacy_ownership(ingestion, memory, documents)

    owned_ids = set(
        await run_in_threadpool(memory.get_owned_document_ids, owner_user_id)
    )
    return [
        document
        for document in documents
        if document.get("document_id") in owned_ids
    ]


async def get_owned_document_ids(
    ingestion: Any,
    memory: ChatMemory,
    owner_user_id: str,
) -> list[str]:
    await _ensure_legacy_ownership(ingestion, memory)
    return await run_in_threadpool(
        memory.get_owned_document_ids,
        owner_user_id,
    )
