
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

        self.embeddings = HuggingFaceEmbeddings(
            model_name=MODEL_NAME,
            encode_kwargs={
                "normalize_embeddings": True
            }
        )

        self.vector_store = Chroma(
            collection_name="local_rag",
            embedding_function=self.embeddings,
            persist_directory=CHROMA_DIR
        )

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
