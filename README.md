<<<<<<< HEAD
# local-rag-document-assistant
# local-rag-document-assistant
# local-rag-document-assistant
=======
# Local RAG Document Assistant

A lightweight, local-first Retrieval-Augmented Generation (RAG) application built with **LangChain, Hugging Face Sentence Transformers, ChromaDB, and Ollama**.

The application allows users to ask questions about their own documents. It retrieves relevant information using semantic search and generates context-aware answers using a locally running Large Language Model (LLM).

No OpenAI or Google API key is required.

## Architecture

The application consists of two main workflows:

### 1. Document Ingestion Pipeline

```text
TXT Documents
     |
     v
Document Loader
     |
     v
Text Splitter
     |
     v
BGE Embedding Model
(BAAI/bge-small-en-v1.5)
     |
     v
ChromaDB Vector Store
```

### 2. Retrieval and Generation Pipeline

```text
User Question
     |
     v
BGE Embedding Model
     |
     v
ChromaDB Retriever
     |
     v
Retrieve Relevant Chunks
     |
     v
Prompt + Retrieved Context
     |
     v
Ollama Local LLM
     |
     v
Generated Answer + Sources
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| LangChain | RAG orchestration |
| Sentence Transformers | Local embedding generation |
| BAAI/bge-small-en-v1.5 | Text embedding model |
| ChromaDB | Vector database |
| Ollama | Local LLM inference |
| Qwen 3 8B | Answer generation |
| uv | Python dependency management |

## Features

- Automatic document ingestion.
- TXT document loading.
- Recursive text splitting.
- Local embedding generation.
- 384-dimensional BGE embeddings.
- Persistent vector storage with ChromaDB.
- Semantic similarity search.
- Context-aware answer generation.
- Local LLM inference through Ollama.
- Source document identification.
- Interactive command-line interface.

## Project Structure

```text
local-rag-assistant/
│
├── data/
│   ├── kubernetes.txt
│   └── docker.txt
│
├── chroma_db/
│   └── Vector database files
│
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   └── rag.py
│
├── main.py
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

## Prerequisites

Before running the application, install:

- Python 3.10 or newer.
- uv package manager.
- Ollama.
- A compatible local Ollama model.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/local-rag-assistant.git

cd local-rag-assistant
```

### 2. Install dependencies

```bash
uv sync
```

If dependencies have not yet been added to your project, install them using:

```bash
uv add langchain langchain-core langchain-community
uv add langchain-huggingface langchain-chroma
uv add langchain-ollama langchain-text-splitters
uv add sentence-transformers chromadb
```

### 3. Install Ollama

Download Ollama from:

https://ollama.com/

Pull the Qwen model:

```bash
ollama pull qwen3:8b
```

Verify the model:

```bash
ollama list
```

Make sure Ollama is running before starting the application.

If you use a different model, update `LLM_MODEL` in `src/rag.py`.

### 4. Add documents

Place your `.txt` documents inside the `data/` directory.

Example:

```text
data/
├── kubernetes.txt
├── docker.txt
└── python.txt
```

### 5. Run the application

Start the complete RAG workflow with one command:

```bash
uv run python main.py
```

The application automatically:

1. Loads documents.
2. Splits documents into chunks.
3. Generates embeddings.
4. Stores vectors in ChromaDB.
5. Initializes the retriever.
6. Initializes the Ollama LLM.
7. Starts the interactive question-answering interface.

## Example Usage

```text
============================================================
       LOCAL RAG DOCUMENT ASSISTANT
============================================================

[INFO] Loaded 2 documents.
[INFO] Generated document chunks.
[INFO] Documents embedded and stored in ChromaDB.

[INFO] RAG application is ready!

You: What is Kubernetes?

Assistant:
Kubernetes is an open-source container orchestration
platform used to deploy, scale, and manage containerized
applications.

Retrieved Sources:
- kubernetes.txt

============================================================
```

*Example output. Actual responses depend on the documents and local LLM.*

## How RAG Works

Retrieval-Augmented Generation combines information retrieval with language generation.

### Step 1: Document Loading

The application reads documents from the `data/` directory.

### Step 2: Text Chunking

Documents are split into smaller pieces using `RecursiveCharacterTextSplitter`.

Current configuration:

```python
chunk_size=500
chunk_overlap=100
```

### Step 3: Embedding Generation

The BGE model converts each text chunk into a numerical vector.

Model:

```text
BAAI/bge-small-en-v1.5
```

Embedding dimensions:

```text
384
```

### Step 4: Vector Storage

ChromaDB stores the document embeddings, text chunks, and metadata.

### Step 5: Semantic Retrieval

The user's question is converted into an embedding and compared against stored document vectors.

The application retrieves the top three relevant chunks.

### Step 6: Answer Generation

The retrieved chunks are passed to the Ollama LLM as context.

The LLM generates an answer based on the available context.

## Current Limitations

This is a learning-focused mini project, not a production-ready RAG platform.

Current limitations include:

- Supports TXT documents only.
- Uses basic similarity-based retrieval.
- Rebuilds the ChromaDB collection during application startup.
- Does not yet support incremental document indexing.
- No reranking or hybrid search.
- No conversation memory.
- No automated retrieval evaluation.

## Future Improvements

Planned enhancements:

- [ ] Support PDF, DOCX, and Markdown documents.
- [ ] Implement incremental document ingestion.
- [ ] Add metadata filtering.
- [ ] Implement Maximum Marginal Relevance (MMR).
- [ ] Add hybrid search.
- [ ] Integrate cross-encoder reranking.
- [ ] Add conversation memory.
- [ ] Build a Streamlit web interface.
- [ ] Add RAG evaluation and hallucination checks.
- [ ] Integrate LangGraph for advanced agentic RAG workflows.

## Learning Objectives

This project demonstrates practical implementation of:

- Embedding models and vector representations.
- Document chunking and preprocessing.
- Vector databases.
- Semantic similarity search.
- Retrieval-Augmented Generation.
- Local LLM integration.
- LangChain application architecture.

## License

This project is intended for educational and experimental purposes.

---

**Built to learn and experiment with Local AI, Semantic Search, and Retrieval-Augmented Generation.**
>>>>>>> origin/main
