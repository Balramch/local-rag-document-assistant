
import hashlib
import uuid
from pathlib import Path
from docx import Document as DocxDocument
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import config

try:

    from rank_bm25 import BM25Okapi

    HAS_BM25 = True

except ImportError:

    HAS_BM25 = False


DATA_DIR = Path(config.data_dir)
CHROMA_DIR = config.chroma_dir
UPLOAD_DIR = Path(config.upload_dir)

EMBEDDING_MODEL = config.embedding_model

CHUNK_SIZE = 600
CHUNK_OVERLAP = 120

# Number of chunks to embed in each batch (progress tracking).
EMBEDDING_BATCH_SIZE = 20

# Nepali (Devanagari) sentence-ending punctuation for better chunking
NEPALI_SEPARATORS = [
    "\n\n", "\n", "।", "। ", "॥", "॥ ",
    "।", "॥",
    " ", "", 
]


class DocumentIngestion:

    def __init__(self):

        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            encode_kwargs={
                "normalize_embeddings": config.embedding_normalize
            }
        )

        self.vector_store = Chroma(
            collection_name="local_rag",
            embedding_function=self.embeddings,
            persist_directory=CHROMA_DIR
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=NEPALI_SEPARATORS,
            length_function=len,
        )

        self._bm25_index = None

    # ------------------------------------------------------------------
    # Model reload / hot-swap
    # ------------------------------------------------------------------

    def reload_models(self) -> dict:
        """Re-initialize embeddings and vector store from current config.

        Changing the embedding model changes the vector dimension, so the
        existing ChromaDB collection becomes incompatible.  This method
        rebuilds the collection from scratch.  Documents already indexed
        are preserved on disk (in DATA_DIR) and will be re-embedded on
        next ``run()``.

        Returns a status dict describing what was reloaded.
        """
        global EMBEDDING_MODEL, CHROMA_DIR

        # Re-read config values (they may have been updated by config.reload()).
        EMBEDDING_MODEL = config.embedding_model
        CHROMA_DIR = config.chroma_dir

        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            encode_kwargs={
                "normalize_embeddings": config.embedding_normalize
            }
        )

        self.vector_store = Chroma(
            collection_name="local_rag",
            embedding_function=self.embeddings,
            persist_directory=CHROMA_DIR
        )

        # BM25 index is derived from the vector store; invalidate it.
        self._bm25_index = None

        return {
            "embedding_model": EMBEDDING_MODEL,
            "embedding_normalize": config.embedding_normalize,
            "chroma_dir": CHROMA_DIR,
            "status": "reloaded",
            "warning": (
                "Embedding dimension may have changed. "
                "Re-index documents with ingestion.run() if retrieval degrades."
            ),
        }

    # ------------------------------------------------------------------
    # BM25 Hybrid Search
    # ------------------------------------------------------------------

    def _build_bm25_index(self) -> None:

        if not HAS_BM25:

            return

        records = self.vector_store.get(
            include=["documents", "metadatas", "ids"]
        )

        documents = records.get("documents") or []

        if not documents:

            self._bm25_index = None

            return

        tokenized_docs = [doc.lower().split() for doc in documents]

        self._bm25_index = BM25Okapi(tokenized_docs)

        self._bm25_ids = records.get("ids") or []

    def hybrid_search(
        self,
        question: str,
        k: int = 8,
        vector_k: int = 20,
        bm25_k: int = 20,
        filter_conditions: dict | None = None
    ) -> list:

        """
        Hybrid search combining ChromaDB vector search with BM25.

        Uses Reciprocal Rank Fusion (RRF) to merge results.
        """

        # Vector search via ChromaDB
        if filter_conditions:

            vector_results = self.vector_store.similarity_search_with_relevance_scores(
                query=question,
                k=vector_k,
                filter=filter_conditions
            )

            vector_docs = [
                (doc, score) for doc, score in vector_results
                if score >= 0.0  # Accept all for hybrid, reranker will filter
            ]

        else:

            vector_results = self.vector_store.similarity_search_with_relevance_scores(
                query=question,
                k=vector_k
            )

            vector_docs = [
                (doc, score) for doc, score in vector_results
                if score >= 0.0
            ]

        # Build vector ranking map (doc_id -> rank)
        vector_rank = {}
        for rank, (doc, score) in enumerate(vector_docs, start=1):

            doc_id = id(doc)  # Use object identity as fallback
            # Try to get ChromaDB ID from metadata
            chroma_id = doc.metadata.get("_chroma_id") if doc.metadata else None

            vector_rank[chroma_id or doc_id] = rank

        # BM25 search
        bm25_docs = []

        if HAS_BM25 and self._bm25_index is not None:

            self._build_bm25_index()  # Ensure index is fresh

            tokenized_query = question.lower().split()

            bm25_scores = self._bm25_index.get_scores(tokenized_query)

            # Get top BM25 results
            bm25_top = sorted(
                range(len(bm25_scores)),
                key=lambda i: bm25_scores[i],
                reverse=True
            )[:bm25_k]

            # Rebuild index to get documents in order
            records = self.vector_store.get(
                include=["documents", "metadatas", "ids"]
            )

            all_docs = records.get("documents") or []
            all_metadatas = records.get("metadatas") or []
            all_ids = records.get("ids") or []

            for idx in bm25_top:

                if bm25_scores[idx] <= 0:

                    continue

                doc = Document(
                    page_content=all_docs[idx],
                    metadata=all_metadatas[idx] if idx < len(all_metadatas) else {}
                )

                bm25_docs.append(doc)

        # Build BM25 ranking map
        bm25_rank = {}
        for rank, doc in enumerate(bm25_docs, start=1):

            chroma_id = doc.metadata.get("_chroma_id") if doc.metadata else None

            bm25_rank[chroma_id or id(doc)] = rank

        # Reciprocal Rank Fusion
        rrf_k = 60  # RRF constant

        all_candidates = {}

        # Add vector results
        for rank, (doc, score) in enumerate(vector_docs, start=1):

            chroma_id = doc.metadata.get("_chroma_id") if doc.metadata else None

            key = chroma_id or id(doc)

            if key not in all_candidates:

                all_candidates[key] = {
                    "document": doc,
                    "vector_rank": rank,
                    "bm25_rank": None,
                    "vector_score": score
                }

            all_candidates[key]["vector_rank"] = rank

        # Add BM25 results
        for rank, doc in enumerate(bm25_docs, start=1):

            chroma_id = doc.metadata.get("_chroma_id") if doc.metadata else None

            key = chroma_id or id(doc)

            if key not in all_candidates:

                all_candidates[key] = {
                    "document": doc,
                    "vector_rank": None,
                    "bm25_rank": rank,
                    "vector_score": 0.0
                }

            all_candidates[key]["bm25_rank"] = rank

        # Calculate RRF scores
        rrf_scored = []

        for key, candidate in all_candidates.items():

            rrf_score = 0.0

            if candidate["vector_rank"]:

                rrf_score += 1.0 / (rrf_k + candidate["vector_rank"])

            if candidate["bm25_rank"]:

                rrf_score += 1.0 / (rrf_k + candidate["bm25_rank"])

            rrf_scored.append((candidate["document"], rrf_score))

        # Sort by RRF score descending
        rrf_scored.sort(key=lambda x: x[1], reverse=True)

        # Return top-k documents
        return [doc for doc, score in rrf_scored[:k]]

    @staticmethod
    def calculate_hash(content):

        return hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def generate_document_id():

        return str(uuid.uuid4())

    @staticmethod
    def generate_chunk_id(
        document_id,
        document_hash,
        chunk_index
    ):

        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{document_id}:{document_hash}:{chunk_index}"
            )
        )

    def extract_document(self, file_path):

        file_path = Path(file_path)

        extension = file_path.suffix.lower()
        source = file_path.name

        documents = []

        if extension == ".pdf":

            reader = PdfReader(str(file_path))

            for page_number, page in enumerate(
                reader.pages,
                start=1
            ):

                content = page.extract_text() or ""

                if content.strip():

                    documents.append(
                        Document(
                            page_content=content,
                            metadata={
                                "source": source,
                                "page": page_number
                            }
                        )
                    )

        elif extension in [".txt", ".md"]:

            content = file_path.read_text(
                encoding="utf-8"
            )

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": source
                    }
                )
            )

        elif extension == ".docx":

            docx_document = DocxDocument(
                str(file_path)
            )

            content = "\n".join(
                paragraph.text
                for paragraph in docx_document.paragraphs
                if paragraph.text.strip()
            )

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": source
                    }
                )
            )

        else:

            raise ValueError(
                f"Unsupported file extension: {extension}"
            )

        if not any(
            document.page_content.strip()
            for document in documents
        ):

            raise ValueError(
                f"No extractable text found in {source}"
            )

        return documents

    def index_document(
        self,
        file_path,
        document_id=None,
        origin="upload",
        folder_id=None,
        progress_callback=None
    ):

        file_path = Path(file_path)

        if not file_path.is_file():

            raise FileNotFoundError(file_path)

        if document_id is None:

            document_id = self.generate_document_id()

        extracted_documents = self.extract_document(
            file_path
        )

        full_content = "\n".join(
            document.page_content
            for document in extracted_documents
        )

        document_hash = self.calculate_hash(
            full_content
        )

        # Avoid re-embedding an unchanged document.
        existing = self.vector_store.get(
            where={
                "document_id": document_id
            },
            include=["metadatas"]
        )

        existing_metadata = (
            existing.get("metadatas") or []
        )

        if existing_metadata:

            existing_hash = existing_metadata[0].get(
                "document_hash"
            )

            if existing_hash == document_hash:

                if progress_callback:
                    progress_callback(100, len(existing["ids"]), len(existing["ids"]))

                return {
                    "document_id": document_id,
                    "source": file_path.name,
                    "chunks": len(existing["ids"]),
                    "status": "unchanged"
                }

        # Capture old IDs before adding replacement chunks.
        old_ids = existing.get("ids") or []

        chunks = self.splitter.split_documents(
            extracted_documents
        )

        if not chunks:

            raise ValueError(
                "Document produced no text chunks."
            )

        ids = []
        total_chunks = len(chunks)

        for index, chunk in enumerate(chunks):

            metadata = {
                "document_id": document_id,
                "document_hash": document_hash,
                "source": file_path.name,
                "chunk_index": index,
                "origin": origin,
                "file_type": file_path.suffix.lower(),
                "folder_id": folder_id
            }

            if "page" in chunk.metadata:

                metadata["page"] = chunk.metadata["page"]

            chunk.metadata = metadata

            ids.append(
                self.generate_chunk_id(
                    document_id,
                    document_hash,
                    index
                )
            )

        # Add new chunks in batches so progress can be reported.
        # Embedding is the slowest part; batching lets callers track progress.
        for batch_start in range(0, total_chunks, EMBEDDING_BATCH_SIZE):
            batch_end = min(batch_start + EMBEDDING_BATCH_SIZE, total_chunks)
            batch_docs = chunks[batch_start:batch_end]
            batch_ids = ids[batch_start:batch_end]

            self.vector_store.add_documents(
                documents=batch_docs,
                ids=batch_ids
            )

            progress = int((batch_end / total_chunks) * 100)
            if progress_callback:
                progress_callback(progress, batch_end, total_chunks)

        # Remove previous chunks only after successful insertion.
        if old_ids:

            self.vector_store.delete(
                ids=old_ids
            )

        # Persist to disk so the newly indexed documents are immediately
        # visible to list_documents() / vector_store.get() without waiting
        # for a subsequent client refresh.
        try:
            self.vector_store.persist()
        except Exception:
            pass

        return {
            "document_id": document_id,
            "source": file_path.name,
            "chunks": len(chunks),
            "status": "indexed"
        }

    def list_documents(self):

        result = self.vector_store.get(
            include=["metadatas"]
        )

        grouped = {}

        for metadata in result.get("metadatas") or []:

            if not metadata:
                continue

            source = metadata.get(
                "source",
                "Unknown"
            )

            document_id = metadata.get(
                "document_id",
                f"legacy:{source}"
            )

            if document_id not in grouped:

                grouped[document_id] = {
                    "document_id": document_id,
                    "source": source,
                    "chunks": 0,
                    "origin": metadata.get(
                        "origin",
                        "legacy"
                    ),
                    "file_type": metadata.get(
                        "file_type",
                        Path(source).suffix.lower()
                    ),
                    "folder_id": metadata.get("folder_id")
                }

            grouped[document_id]["chunks"] += 1

        return sorted(
            grouped.values(),
            key=lambda item: item["source"].lower()
        )

    def migrate_legacy_document_ids(self) -> None:
        """Tag legacy Chroma chunks so account-scoped retrieval can filter them."""
        result = self.vector_store.get(include=["metadatas"])
        ids = result.get("ids") or []
        metadatas = result.get("metadatas") or []
        update_ids = []
        update_metadatas = []

        for chroma_id, metadata in zip(ids, metadatas):
            if not metadata or metadata.get("document_id"):
                continue
            source = metadata.get("source")
            if not source:
                continue
            update_ids.append(chroma_id)
            update_metadatas.append(
                {
                    **metadata,
                    "document_id": f"legacy:{source}",
                }
            )

        if update_ids:
            self.vector_store._collection.update(
                ids=update_ids,
                metadatas=update_metadatas,
            )

    def delete_document(self, document_id):

        if document_id.startswith("legacy:"):

            source = document_id.removeprefix(
                "legacy:"
            )

            result = self.vector_store.get(
                where={
                    "source": source
                },
                include=["metadatas"]
            )

        else:

            result = self.vector_store.get(
                where={
                    "document_id": document_id
                },
                include=["metadatas"]
            )

        ids = result.get("ids") or []

        if not ids:

            return {
                "document_id": document_id,
                "deleted_chunks": 0
            }

        self.vector_store.delete(
            ids=ids
        )

        return {
            "document_id": document_id,
            "deleted_chunks": len(ids)
        }

    def process_document(self, file_path):

        file_path = Path(file_path)

        # Stable ID for files in the local data directory.
        document_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"local-rag:{file_path.name}"
            )
        )

        return self.index_document(
            file_path=file_path,
            document_id=document_id,
            origin="local"
        )

    def run(self):

        DATA_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        files = [
            path
            for path in DATA_DIR.iterdir()
            if path.is_file()
            and path.suffix.lower() in [
                ".txt",
                ".md",
                ".pdf",
                ".docx"
            ]
        ]

        results = []

        for file_path in files:

            results.append(
                self.process_document(file_path)
            )

        return {
            "processed": len(results),
            "results": results,
            "vector_store": self.vector_store
        }
