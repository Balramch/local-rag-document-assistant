
<<<<<<< HEAD
import hashlib
=======
>>>>>>> origin/main
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


DATA_DIR = Path("data")
CHROMA_DIR = "chroma_db"

MODEL_NAME = "BAAI/bge-small-en-v1.5"


class DocumentIngestion:

    def __init__(self):

<<<<<<< HEAD
        # Initialize embedding model
=======
>>>>>>> origin/main
        self.embeddings = HuggingFaceEmbeddings(
            model_name=MODEL_NAME,
            encode_kwargs={
                "normalize_embeddings": True
            }
        )

<<<<<<< HEAD
        # Connect to persistent ChromaDB
=======
>>>>>>> origin/main
        self.vector_store = Chroma(
            collection_name="local_rag",
            embedding_function=self.embeddings,
            persist_directory=CHROMA_DIR
        )

<<<<<<< HEAD
        # Initialize text splitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=50
        )

    @staticmethod
    def calculate_hash(content):
        """Generate SHA-256 hash of document content."""

        return hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def generate_chunk_id(source, chunk_index, content):
        """Generate deterministic ID for each chunk."""

        raw_id = f"{source}:{chunk_index}:{content}"

        return hashlib.sha256(
            raw_id.encode("utf-8")
        ).hexdigest()

    def get_existing_documents(self):
        """Read indexed document metadata from ChromaDB."""

        result = self.vector_store.get(
            include=["metadatas"]
        )

        existing = {}

        for metadata in result.get("metadatas", []):
            if not metadata:
                continue

            source = metadata.get("source")
            document_hash = metadata.get("document_hash")

            if source and document_hash:
                existing[source] = document_hash

        return existing

    def process_document(self, file_path):
        """Load, split and index one document."""

        source = file_path.name

        content = file_path.read_text(
            encoding="utf-8"
        )

        document_hash = self.calculate_hash(content)

        # Check if the document has already been indexed
        existing = self.get_existing_documents()

        if existing.get(source) == document_hash:
            print(f"[SKIP] Unchanged: {source}")
            return

        # Remove old chunks if the document has changed
        if source in existing:
            print(f"[UPDATE] Modified: {source}")

            self.vector_store.delete(
                where={"source": source}
            )
        else:
            print(f"[NEW] Indexing: {source}")

        document = Document(
            page_content=content,
            metadata={
                "source": source,
                "document_hash": document_hash
            }
        )

        chunks = self.splitter.split_documents(
            [document]
        )

        if not chunks:
            print(f"[WARNING] No text chunks generated: {source}")
            return

        # Add chunk-specific metadata
        for index, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = index

        # Generate deterministic IDs
        ids = [
            self.generate_chunk_id(
                source,
                index,
                chunk.page_content
            )
            for index, chunk in enumerate(chunks)
        ]

        # Generate embeddings and save vectors
        self.vector_store.add_documents(
            documents=chunks,
            ids=ids
        )

        print(
            f"[SUCCESS] Indexed {source}: "
            f"{len(chunks)} chunks"
        )

    def remove_deleted_documents(self):
        """Remove indexed documents no longer present in data/."""

        existing = self.get_existing_documents()

        current_files = {
            file_path.name
            for file_path in DATA_DIR.glob("*.txt")
        }

        for source in existing:

            if source not in current_files:

                print(f"[DELETE] Removed source: {source}")

                self.vector_store.delete(
                    where={"source": source}
                )

    def run(self):
        """Execute incremental document ingestion."""

        DATA_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        files = list(DATA_DIR.glob("*.txt"))

        if not files:
            raise ValueError(
                "No TXT documents found in data/"
            )

        print("\n[INGESTION] Starting document synchronization...\n")

        # Remove deleted source documents
        self.remove_deleted_documents()

        # Process new and modified documents
        for file_path in files:
            self.process_document(file_path)

        print("\n[INGESTION] Synchronization completed.")

        return self.vector_store
=======
    def load_documents(self):

        documents = []

        for file_path in DATA_DIR.glob("*.txt"):

            content = file_path.read_text(encoding="utf-8")

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": file_path.name
                    }
                )
            )

        if not documents:
            raise ValueError("No documents found in data directory.")

        print(f"[INFO] Loaded {len(documents)} documents.")

        return documents

    def split_documents(self, documents):

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )

        chunks = splitter.split_documents(documents)

        print(f"[INFO] Generated {len(chunks)} chunks.")

        return chunks

    def create_vector_store(self, chunks):

        # Reset collection to avoid duplicate chunks
        self.vector_store.reset_collection()

        self.vector_store.add_documents(chunks)

        print("[INFO] Documents embedded and stored in ChromaDB.")

        return self.vector_store

    def run(self):

        documents = self.load_documents()

        chunks = self.split_documents(documents)

        vector_store = self.create_vector_store(chunks)

        return vector_store
>>>>>>> origin/main
