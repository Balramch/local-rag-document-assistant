"""Parent-Document Retrieval.

Indexes small chunks for precise vector retrieval, but returns larger
parent documents (full pages/sections) as generation context. This
reduces "lost in the middle" and gives better citations while keeping
retrieval precision.

Metadata contract:
  * Chunk documents: ``parent_id`` set, ``chunk_type="chunk"``
  * Parent documents: ``parent_id`` set, ``chunk_type="parent"``, contains full text
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from langchain_core.documents import Document

from config import config, estimate_tokens


@dataclass
class ParentChunk:
    """A small retrieval chunk linked to a parent document."""

    chunk_id: str
    parent_id: str
    content: str
    metadata: dict


@dataclass
class ParentDocument:
    """A larger parent document used as generation context."""

    parent_id: str
    content: str
    metadata: dict


class ParentDocumentIndex:
    """Manages parent documents and their chunks in ChromaDB.

    Uses a single Chroma collection with a ``chunk_type`` metadata field
    to distinguish between retrieval chunks and parent documents.
    """

    CHUNK_TYPE_CHUNK = "chunk"
    CHUNK_TYPE_PARENT = "parent"

    def __init__(self, ingestion) -> None:
        self.ingestion = ingestion
        self.vector_store = ingestion.vector_store

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_document_with_parents(
        self,
        file_path,
        document_id: str | None = None,
        origin: str = "upload",
        folder_id: str | None = None,
        parent_chunk_size: int = 2400,
        progress_callback=None,
        stage_callback=None,
    ) -> dict:
        """Index a document with both small chunks and parent documents.

        Small chunks (600 chars) are used for vector retrieval.
        Parent documents (2400 chars) are used as generation context.
        Each chunk references its parent via ``parent_id``.
        """
        from pathlib import Path

        file_path = Path(file_path)

        if document_id is None:
            document_id = str(uuid.uuid4())

        if stage_callback:
            stage_callback("extracting")
        extracted_documents = self.ingestion.extract_document(file_path)

        full_content = "\n".join(
            document.page_content for document in extracted_documents
        )
        document_hash = self.ingestion.calculate_hash(full_content)

        if stage_callback:
            stage_callback("checking_existing")
        existing = self.vector_store.get(
            where={"document_id": document_id}, include=["metadatas"]
        )
        existing_metadata = existing.get("metadatas") or []
        existing_ids = existing.get("ids") or []

        # Build parent documents from extracted pages/sections.
        if stage_callback:
            stage_callback("chunking")
        parents: list[ParentDocument] = []
        for extracted in extracted_documents:
            content = extracted.page_content.strip()
            if not content:
                continue

            # Split large pages into parent-sized pieces.
            parent_texts = self._split_into_parents(content, parent_chunk_size)

            for parent_index, parent_text in enumerate(parent_texts):
                parent_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{document_id}:{extracted.metadata.get('page', 0)}:{parent_index}",
                    )
                )
                parents.append(
                    ParentDocument(
                        parent_id=parent_id,
                        content=parent_text,
                        metadata={
                            "document_id": document_id,
                            "document_hash": document_hash,
                            "source": file_path.name,
                            "parent_id": parent_id,
                            "parent_index": parent_index,
                            "chunk_type": self.CHUNK_TYPE_PARENT,
                            "origin": origin,
                            "file_type": file_path.suffix.lower(),
                            "folder_id": folder_id,
                            "page": extracted.metadata.get("page"),
                        },
                    )
                )

        # Build small chunks from parent documents.
        chunks: list[ParentChunk] = []
        splitter = self.ingestion.splitter

        for parent in parents:
            parent_docs = splitter.split_text(parent.content)
            for chunk_index, chunk_text in enumerate(parent_docs):
                chunk_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{parent.parent_id}:chunk:{chunk_index}",
                    )
                )
                chunks.append(
                    ParentChunk(
                        chunk_id=chunk_id,
                        parent_id=parent.parent_id,
                        content=chunk_text,
                        metadata={
                            "document_id": document_id,
                            "document_hash": document_hash,
                            "source": file_path.name,
                            "parent_id": parent.parent_id,
                            "chunk_index": chunk_index,
                            "chunk_type": self.CHUNK_TYPE_CHUNK,
                            "origin": origin,
                            "file_type": file_path.suffix.lower(),
                            "folder_id": folder_id,
                            "page": parent.metadata.get("page"),
                        },
                    )
                )

        if not chunks:
            raise ValueError("Document produced no text chunks.")

        from src.ingestion import EMBEDDING_BATCH_SIZE

        complete_existing_index = (
            len(existing_metadata) == len(existing_ids) == len(parents) + len(chunks)
            and all(
                metadata and metadata.get("document_hash") == document_hash
                for metadata in existing_metadata
            )
            and sum(
                metadata.get("chunk_type") == self.CHUNK_TYPE_PARENT
                for metadata in existing_metadata
                if metadata
            )
            == len(parents)
            and sum(
                metadata.get("chunk_type") == self.CHUNK_TYPE_CHUNK
                for metadata in existing_metadata
                if metadata
            )
            == len(chunks)
        )
        if complete_existing_index:
            if progress_callback:
                progress_callback(100, len(chunks), len(chunks))
            if stage_callback:
                stage_callback("saving")
            return {
                "document_id": document_id,
                "source": file_path.name,
                "chunks": len(chunks),
                "parents": len(parents),
                "status": "unchanged",
            }

        if existing_ids:
            self.vector_store.delete(ids=existing_ids)

        # Add parents first (so chunks can reference them).
        parent_docs = [
            Document(
                page_content=p.content,
                metadata=p.metadata,
            )
            for p in parents
        ]
        parent_ids = [p.parent_id for p in parents]

        if stage_callback:
            stage_callback("embedding_parents")
        for batch_start in range(0, len(parent_docs), EMBEDDING_BATCH_SIZE):
            batch_end = min(batch_start + EMBEDDING_BATCH_SIZE, len(parent_docs))
            self.vector_store.add_documents(
                documents=parent_docs[batch_start:batch_end],
                ids=parent_ids[batch_start:batch_end],
            )

        # Add chunks in batches.
        chunk_docs = [
            Document(
                page_content=c.content,
                metadata=c.metadata,
            )
            for c in chunks
        ]
        chunk_ids = [c.chunk_id for c in chunks]

        total_chunks = len(chunk_docs)
        if stage_callback:
            stage_callback("embedding_chunks")

        for batch_start in range(0, total_chunks, EMBEDDING_BATCH_SIZE):
            batch_end = min(batch_start + EMBEDDING_BATCH_SIZE, total_chunks)
            batch_docs = chunk_docs[batch_start:batch_end]
            batch_ids = chunk_ids[batch_start:batch_end]

            self.vector_store.add_documents(documents=batch_docs, ids=batch_ids)

            if progress_callback:
                progress = int((batch_end / total_chunks) * 100)
                progress_callback(progress, batch_end, total_chunks)

        if stage_callback:
            stage_callback("saving")
        try:
            self.vector_store.persist()
        except Exception:  # noqa: S110, BLE001
            pass

        return {
            "document_id": document_id,
            "source": file_path.name,
            "chunks": len(chunks),
            "parents": len(parents),
            "status": "indexed",
        }

    # ------------------------------------------------------------------
    # Retrieval with parent expansion
    # ------------------------------------------------------------------

    def retrieve_with_parents(
        self,
        question: str,
        k: int = 8,
        fetch_k: int = 40,
        filter_conditions: dict | None = None,
        max_parent_tokens: int = 3500,
    ) -> tuple[list[Document], list[Document], float]:
        """Retrieve small chunks, then expand to parent documents.

        Returns:
            (parent_documents, chunk_documents, retrieve_latency_ms)

        ``parent_documents`` are the expanded parents used for generation
        context. ``chunk_documents`` are the originally retrieved chunks
        (kept for citation/source tracking).
        """
        import time

        start_time = time.perf_counter()

        # Step 1: Retrieve small chunks via MMR or similarity.
        chunk_filter = {"chunk_type": self.CHUNK_TYPE_CHUNK}
        if filter_conditions:
            if filter_conditions.get("$and"):
                and_filters = list(filter_conditions["$and"])
                if not any(
                    isinstance(clause, dict)
                    and clause.get("chunk_type") == self.CHUNK_TYPE_CHUNK
                    for clause in and_filters
                ):
                    and_filters.append(chunk_filter)
                chunk_filter_conditions = {"$and": and_filters}
            elif filter_conditions.get("chunk_type") == self.CHUNK_TYPE_CHUNK:
                chunk_filter_conditions = filter_conditions
            else:
                chunk_filter_conditions = {
                    "$and": [filter_conditions, chunk_filter],
                }
        else:
            chunk_filter_conditions = chunk_filter

        chunk_results = self.vector_store.max_marginal_relevance_search(
            query=question,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=config.mmr_lambda,
            filter=chunk_filter_conditions,
        )

        # Step 2: Collect unique parent IDs from retrieved chunks.
        parent_ids: list[str] = []
        seen_parents: set[str] = set()

        for doc in chunk_results:
            parent_id = doc.metadata.get("parent_id") if doc.metadata else None
            if parent_id and parent_id not in seen_parents:
                seen_parents.add(parent_id)
                parent_ids.append(parent_id)

        # Step 3: Fetch parent documents by ID.
        parent_docs: list[Document] = []

        if parent_ids:
            parent_records = self.vector_store.get(
                ids=parent_ids,
                include=["documents", "metadatas"],
            )

            parent_docs_by_id = {}
            ids = parent_records.get("ids") or []
            documents = parent_records.get("documents") or []
            metadatas = parent_records.get("metadatas") or []

            for pid, content, metadata in zip(ids, documents, metadatas):
                parent_docs_by_id[pid] = Document(
                    page_content=content or "",
                    metadata=metadata or {},
                )

            # Preserve the order in which parents were first encountered.
            for pid in parent_ids:
                if pid in parent_docs_by_id:
                    parent_docs.append(parent_docs_by_id[pid])

        # Step 4: Truncate parents to fit within token budget.
        truncated_parents = self._truncate_parents(parent_docs, max_parent_tokens)

        retrieve_latency_ms = (time.perf_counter() - start_time) * 1000

        return truncated_parents, chunk_results, retrieve_latency_ms

    def expand_chunks_to_parents(
        self,
        chunk_documents: list,
        max_parent_tokens: int = 3500,
    ) -> tuple[list, float]:
        """Expand pre-retrieved chunk documents to their parent documents.

        Used when query expansion has already retrieved chunks via multiple
        queries; this method expands those chunks to parent documents for
        generation context.

        Returns (parent_documents, latency_ms).
        """
        import time

        start_time = time.perf_counter()

        # Collect unique parent IDs from retrieved chunks.
        parent_ids: list[str] = []
        seen_parents: set[str] = set()

        for doc in chunk_documents:
            parent_id = doc.metadata.get("parent_id") if doc.metadata else None
            if parent_id and parent_id not in seen_parents:
                seen_parents.add(parent_id)
                parent_ids.append(parent_id)

        # Fetch parent documents by ID.
        parent_docs: list = []

        if parent_ids:
            parent_records = self.vector_store.get(
                ids=parent_ids,
                include=["documents", "metadatas"],
            )

            parent_docs_by_id = {}
            ids = parent_records.get("ids") or []
            documents = parent_records.get("documents") or []
            metadatas = parent_records.get("metadatas") or []

            for pid, content, metadata in zip(ids, documents, metadatas):
                parent_docs_by_id[pid] = Document(
                    page_content=content or "",
                    metadata=metadata or {},
                )

            # Preserve the order in which parents were first encountered.
            for pid in parent_ids:
                if pid in parent_docs_by_id:
                    parent_docs.append(parent_docs_by_id[pid])

        # Truncate parents to fit within token budget.
        truncated_parents = self._truncate_parents(parent_docs, max_parent_tokens)

        latency_ms = (time.perf_counter() - start_time) * 1000

        return truncated_parents, latency_ms

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _split_into_parents(text: str, max_chars: int) -> list[str]:
        """Split text into parent-sized pieces on sentence boundaries."""
        if len(text) <= max_chars:
            return [text]

        # Simple sentence split on common delimiters.
        import re

        sentences = re.split(r"(?<=[.!?])\s+", text)
        parents = []
        current = ""

        for sentence in sentences:
            if len(current) + len(sentence) + 1 <= max_chars:
                current = (current + " " + sentence).strip() if current else sentence
            else:
                if current:
                    parents.append(current)
                current = sentence

        if current:
            parents.append(current)

        return parents

    def _truncate_parents(
        self, parents: list[Document], max_tokens: int
    ) -> list[Document]:
        """Truncate parent documents to fit within max_tokens."""
        result = []
        used = 0

        for doc in parents:
            content = doc.page_content
            estimated = estimate_tokens(content)

            if used + estimated > max_tokens and result:
                # Try to fit a truncated version.
                remaining = max_tokens - used
                if remaining <= 50:
                    break
                # Truncate content proportionally.
                char_budget = remaining * 4  # ~4 chars per token
                content = content[:char_budget].rsplit(" ", 1)[0]
                if not content:
                    break
                estimated = estimate_tokens(content)

            result.append(
                Document(
                    page_content=content,
                    metadata=doc.metadata,
                )
            )
            used += estimated

        return result
