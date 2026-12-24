# Local RAG Document Assistant

A local-first document assistant with a React web interface, FastAPI backend,
ChromaDB vector store, and Ollama-powered answers. Upload documents, organize
them into folders, and chat with answers grounded in retrieved passages.

Normal chat and document processing use local models; no hosted LLM API key is
required. Embedding and reranker models may need to download the first time
they are used.

## Features

- Upload and preview PDF, TXT, Markdown, and DOCX documents (up to 20 MB).
- Organize documents into folders; upload to a selected folder and rename or
  delete folders.
- Stream chat responses, reply to earlier messages, and edit your questions.
- Search chat history and export conversations as TXT, Markdown, JSON, or PDF
  through the browser print dialog.
- Select knowledge sources and use MMR or similarity retrieval, with an
  optional multi-hop agent workflow and cross-encoder reranking.
- View retrieval/evaluation metrics and choose a Light, Dark, or Color theme.
- Create an administrator during first-run setup; administrators can manage
  accounts and users can update their own profile.

## How it works

```text
PDF / TXT / MD / DOCX
        |
        v
Text extraction and chunking
        |
        v
Local BGE embeddings ---> ChromaDB
                              |
Question ---> retrieval and reranking
                              |
                              v
                    Local Ollama model
                              |
                              v
                    Answer with sources
```

The web application uses FastAPI for authenticated APIs and React/Vite for the
interface. SQLite stores accounts, folders, and chat history. ChromaDB stores
document chunks and embeddings.

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- [Node.js and npm](https://nodejs.org/) for the web frontend
- [Ollama](https://ollama.com/) running locally

The default answer model is `qwen3:8b`. Pull it before starting:

```bash
ollama pull qwen3:8b
```

For Docker Compose, the configured answer model defaults to `llama3.1:8b`.
After starting the services, pull it into the Ollama container so it appears
in the app's model selector:

```bash
docker compose exec ollama ollama pull llama3.1:8b
```

The embedding model is `BAAI/bge-small-en-v1.5`; the reranker is
`cross-encoder/ms-marco-MiniLM-L-6-v2`. Hugging Face model files are downloaded
and cached locally when first needed.

## Run the web application

From the repository root, install the Python dependencies:

```bash
uv sync
```

Start the API in one terminal:

```bash
uv run uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
```

In another terminal, install and start the frontend:

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). On first launch, create
the initial administrator account. Passwords must be at least 12 characters.
There are no default credentials.

The frontend connects to `http://127.0.0.1:8001` by default. To use a different
API URL, set `VITE_API_BASE_URL` in `frontend/.env.local`, for example:

```dotenv
VITE_API_BASE_URL=http://127.0.0.1:8001
```

Interactive API documentation is available at
[http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs).

### Add documents

Upload documents from the web interface, or place supported files in `data/`
and run the CLI workflow below to index them. The web server reuses the
existing ChromaDB collection; it does not automatically ingest `data/` at
startup.

## Run the command-line interface

From the repository root:

```bash
uv run python main.py
```

This indexes supported files from `data/` into ChromaDB and starts an
interactive chat. Available commands include `/mode mmr`,
`/mode similarity`, `/source <filename>`, `/source all`, and `exit`.

## Account data and local storage

Each account has its own documents, folders, chat history, and retrieval
scope. Document APIs, chat retrieval, and user-facing metrics enforce account
ownership. When upgrading an existing database, documents and folders without
an owner are assigned to the earliest administrator on first access.

The main local data paths are:

| Path | Contents |
|---|---|
| `chroma_db/` | ChromaDB collection and document vectors |
| `chat_history.db` | Accounts, sessions, messages, folders, and ownership |
| `uploads/` | Original files uploaded through the web app |
| `data/` | Files indexed by the CLI workflow |

These are local application-level account boundaries within a shared
installation, not separate operating-system accounts or storage locations.

## Configuration

RAG limits and the default context window are defined in `config.py`:

| Setting | Default |
|---|---:|
| Context window | 8,192 tokens |
| Chat history | 15 messages / 2,000 estimated tokens |
| Retrieved context | Up to 4 chunks / 3,500 estimated tokens |
| Generated output | Up to 1,500 tokens |

The default answer model and embedding/reranker settings are in `src/rag.py`
and `src/ingestion.py`, respectively.

## Tests

Run the non-live test suite from the repository root:

```bash
uv run --no-sync pytest -q -m "not live"
```

## Project layout

```text
backend/
  app/
    api/                 Auth, chat, user, model, and document APIs
    services/            RAG and evaluation services
    memory.py            SQLite persistence
    security.py          Authentication helpers
frontend/
  src/
    components/          Chat, sidebar, upload, preview, and settings UI
    App.jsx
src/
  ingestion.py           Document extraction, chunking, and indexing
  rag.py                 Retrieval, reranking, and generation
data/                    CLI-ingested documents
tests/                   Backend tests
config.py                Context and history limits
main.py                  Interactive CLI entry point
```
