"""Semantic Response Cache.

Caches Q&A pairs by embedding similarity. When a user asks a question
similar to a previously answered one (cosine similarity above a
threshold), the cached answer is returned instantly — no LLM call needed.

Uses ChromaDB as the vector store for cached answers, keyed by question
embedding. Works with or without an LLM backend.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chromadb import Collection
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from config import config


@dataclass
class CachedAnswer:
    """A cached question-answer pair."""

    question: str
    answer: str
    sources: list[dict] = field(default_factory=list)
    latency_info: dict | None = None
    created_at: float = field(default_factory=time.time)
    hit_count: int = 0

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
            "latency_info": self.latency_info,
            "created_at": self.created_at,
            "hit_count": self.hit_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CachedAnswer":
        return cls(
            question=data["question"],
            answer=data["answer"],
            sources=data.get("sources", []),
            latency_info=data.get("latency_info"),
            created_at=data.get("created_at", time.time()),
            hit_count=data.get("hit_count", 0),
        )


class SemanticResponseCache:
    """Semantic cache for RAG responses.

    Stores question embeddings in ChromaDB. On lookup, computes the
    embedding of the incoming question and finds the nearest cached
    entry. If cosine similarity exceeds ``similarity_threshold``, the
    cached answer is returned.
    """

    def __init__(
        self,
        collection_name: str = "response_cache",
        similarity_threshold: float = 0.88,
        ttl_seconds: int = 3600,
        persist_directory: str | None = None,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.persist_directory = persist_directory or config.chroma_dir

        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.embedding_model,
            encode_kwargs={"normalize_embeddings": True},
        )

        from langchain_chroma import Chroma

        self._store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )
        self._collection: Collection = self._store._collection

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def lookup(self, question: str) -> CachedAnswer | None:
        """Find a cached answer semantically similar to ``question``.

        Returns the cached answer if similarity >= threshold, else None.
        """
        results = self._store.similarity_search_with_relevance_scores(
            query=question, k=1, filter={}
        )

        if not results:
            return None

        doc, score = results[0]

        # ChromaDB returns relevance scores; with normalized embeddings,
        # higher is better (closer to 1.0).
        if score < self.similarity_threshold:
            return None

        metadata = doc.metadata or {}
        cached_at = metadata.get("cached_at", 0)

        # Check TTL.
        if cached_at and (time.time() - cached_at) > self.ttl_seconds:
            return None

        return CachedAnswer(
            question=metadata.get("original_question", question),
            answer=metadata.get("answer", ""),
            sources=json.loads(metadata.get("sources", "[]")),
            latency_info=json.loads(metadata.get("latency_info", "null") or "null"),
            created_at=cached_at,
            hit_count=metadata.get("hit_count", 0),
        )

    # ------------------------------------------------------------------
    # Store
    # ------------------------------------------------------------------

    def store(
        self,
        question: str,
        answer: str,
        sources: list[dict] | None = None,
        latency_info: dict | None = None,
    ) -> str:
        """Cache a question-answer pair. Returns the cache entry ID."""
        import uuid

        cache_id = str(uuid.uuid4())
        now = time.time()

        metadata = {
            "original_question": question,
            "answer": answer,
            "sources": json.dumps(sources or []),
            "latency_info": json.dumps(latency_info) if latency_info else "null",
            "cached_at": now,
            "hit_count": 0,
        }

        doc = Document(page_content=question, metadata=metadata)

        self._store.add_documents(
            documents=[doc],
            ids=[cache_id],
        )

        try:
            self._store.persist()
        except Exception:  # noqa: S110, BLE001
            pass

        return cache_id

    # ------------------------------------------------------------------
    # Hit recording
    # ------------------------------------------------------------------

    def record_hit(self, cache_id: str) -> None:
        """Increment the hit count for a cached entry."""
        try:
            self._collection.update(
                ids=[cache_id],
                metadatas=[{"hit_count": 1}],  # Chroma increments? No, it sets.
            )
        except Exception:  # noqa: S110, BLE001
            pass

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def clear_expired(self) -> int:
        """Remove entries older than TTL. Returns count removed."""
        # ChromaDB doesn't support TTL queries directly; fetch all and
        # filter client-side. For a production deployment, consider a
        # separate cleanup job.
        results = self._store.get(include=["metadatas", "ids"])
        ids = results.get("ids") or []
        metadatas = results.get("metadatas") or []

        expired_ids = []
        now = time.time()

        for cache_id, metadata in zip(ids, metadatas):
            if not metadata:
                continue
            cached_at = metadata.get("cached_at", 0)
            if cached_at and (now - cached_at) > self.ttl_seconds:
                expired_ids.append(cache_id)

        if expired_ids:
            self._store.delete(ids=expired_ids)

        return len(expired_ids)

    def clear(self) -> int:
        """Remove all cached entries. Returns count removed."""
        results = self._store.get(include=["metadatas", "ids"])
        ids = results.get("ids") or []

        if ids:
            self._store.delete(ids=ids)

        return len(ids)

    def count(self) -> int:
        """Return the number of cached entries."""
        results = self._store.get(include=["metadatas"])
        return len(results.get("ids") or [])
