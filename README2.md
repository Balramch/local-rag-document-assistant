# 🧠 Local RAG Document Assistant

**Private, local-first AI chat with your documents.** Upload PDFs, TXT, MD, and DOCX files — then ask questions and get cited answers powered by Ollama, LangChain, ChromaDB, and a React frontend. Everything runs on your machine. No API keys. No data leaves your computer.

[![Build Status](https://img.shields.io/badge/build-passing-brightgreen)](https://github.com/balram/Agentic-AI/local-rag-assistant)
[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue)](https://python.org)
[![React 19](https://img.shields.io/badge/react-19-61dafb)](https://reactjs.org)
[![FastAPI](https://img.shields.io/badge/fastapi-1.0+-009688)](https://fastapi.tiangolo.com)
[![Ollama](https://img.shields.io/badge/ollama-qwen3:8b-5c3c3c)](https://ollama.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## ✨ Why Local RAG?

Most AI assistants send your data to the cloud. **Local RAG keeps everything on your machine.** Upload sensitive documents, ask questions, and get sourced answers — all without an internet connection after model download.

| Feature | What You Get |
|---------|--------------|
| 🔒 **Private & Local** | No cloud API keys. No data leaves your machine. |
| 📄 **Multi-Format Upload** | PDF, TXT, MD, DOCX (up to 20 MB each). |
| 📁 **Document Folders** | Organize uploads into folders; filter chat by folder. |
| 💬 **Streaming Chat** | Real-time token-by-token responses with source citations. |
| 🔁 **Reply & Edit** | Reply to specific messages; edit your questions and re-generate answers. |
| 🔍 **Chat Search & Export** | Search messages and export chats as TXT, Markdown, JSON, or PDF. |
| 📊 **Evaluation Metrics** | Track faithfulness, answer relevancy, context precision, and recall. |
| 🎨 **Themes** | Dark, Light, and Color themes. |
| 👥 **Multi-User Auth** | Per-user document isolation, chat history, and admin management. |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         FRONTEND (React 19 + Vite)              │
│  • Dark/Light/Color themes                                      │
│  • Streaming chat UI with message bubbles                       │
│  • Folder-based document organization                           │
│  • Reply-to-message & message editing                           │
│  • Chat export (PDF, Markdown, JSON, TXT)                       │
│  • User authentication & profile management                     │
└──────────────────────────┬──────────────────────────────────────┘
                           │ REST + SSE (JSON over HTTP)
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                         BACKEND (FastAPI + Python)              │
│  • REST API: auth, chat, documents, users, models               │
│  • Streaming responses via Server-Sent Events (SSE)             │
│  • JWT-style bearer token auth with PBKDF2 password hashing     │
│  • Per-user data isolation (SQLite owner_user_id)               │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                      RAG PIPELINE                               │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────┐   │
│  │  RETRIEVE   │  │   RERANK     │  │    GENERATE           │   │
│  │  MMR /      │  │   Cross-     │  │   Ollama (qwen3:8b)   │   │
│  │  Similarity │  │   Encoder    │  │   Streaming output    │   │
│  └─────────────┘  └──────────────┘  └─────────────────────┘   │
│         │               │                   │                   │
│         ▼               ▼                   ▼                   │
│  ChromaDB   ←   LangGraph Agent   ←   Sources + Latency        │
│  (BGE embeddings)     (router → retrieve → rerank → grade      │
│   384-dim vectors)      → rewrite loop → generate)             │
└─────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                      STORAGE LAYER                              │
│  ChromaDB     →  Vector embeddings (BAAI/bge-small-en-v1.5)    │
│  SQLite     →  Users, sessions, messages, folders, evaluations  │
│  uploads/   →  Original uploaded files                          │
│  data/      →  CLI-indexed documents                            │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.14+** with [uv](https://docs.astral.sh/uv/)
- **Node.js** and **npm** (for the frontend)
- **Ollama** running locally (`ollama serve`)

### 1. Pull the LLM Model

```bash
ollama pull qwen3:8b
```

The embedding model (`BAAI/bge-small-en-v1.5`) and reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) download automatically on first use.

### 2. Start the Backend

```bash
# Clone the repo
git clone https://github.com/balram/Agentic-AI/local-rag-assistant.git
cd local-rag-assistant

# Install Python dependencies
uv sync

# Start the FastAPI server
uv run uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
```

### 3. Start the Frontend

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

Open **http://127.0.0.1:5173** and create your administrator account.

---

## 📖 Usage

### Upload Documents
Drop PDFs, TXT, Markdown, or DOCX files into the upload area. Organize them into folders for targeted retrieval.

### Ask Questions
Ask anything about your documents. Answers come with **source citations** showing which document and page the information came from.

### Reply to Messages
Click **Reply** on any assistant message to ask a follow-up question that references that specific answer.

### Edit & Regenerate
Made a typo? Click the pencil icon on your message, edit it, and the assistant will re-generate its answer based on your corrected question.

### Export Chats
Export any conversation as **PDF, Markdown, JSON, or plain text** — perfect for documentation, research, or sharing.

---

## 🛠️ Project Layout

```
local-rag-assistant/
├── backend/
│   ├── app/
│   │   ├── api/           # REST API routes (auth, chat, docs, users, models)
│   │   ├── services/      # RAG service, LangGraph agent, evaluation
│   │   ├── memory.py      # SQLite persistence layer
│   │   ├── security.py    # PBKDF2 password hashing & token auth
│   │   ├── main.py        # FastAPI application entry point
│   │   └── chat_limits.py # Conversation history limits
│   ├── app/schemas/       # Pydantic request/response models
│   └── config.py          # Context window & retrieval limits
├── frontend/
│   └── src/
│       ├── App.jsx        # Main React application
│       ├── api.js         # Centralized API client
│       ├── App.css        # Dark theme design system
│       └── components/    # 12 React components
├── src/
│   ├── ingestion.py       # Document extraction, chunking, ChromaDB indexing
│   ├── rag.py             # RAG pipeline (retrieve → rerank → generate)
│   ├── rag_agent.py       # LangGraph agentic RAG (multi-hop reasoning)
│   ├── ragas_judge.py     # LLM-as-judge evaluation
│   ├── metrics.py         # Retrieval metrics (Precision@K, Recall@K, MRR, Hit Rate)
│   ├── evaluation.py      # Evaluation utilities
│   └── main.py            # CLI chat interface
├── chroma_db/             # Vector store (document embeddings)
├── chat_history.db        # SQLite (users, sessions, messages, folders)
├── uploads/               # Uploaded document files
├── data/                  # CLI-ingested documents
├── tests/                 # Backend test suite
├── pyproject.toml         # Python project config (uv)
├── package.json           # Node.js project config
└── README.md              # Original documentation
```

---

## 🔧 Configuration

Key settings in `config.py`:

| Setting | Default |
|---------|---------|
| Context Window | 8,192 tokens |
| Chat History | 15 messages / 2,000 tokens |
| Retrieved Context | 4 chunks / 3,500 tokens |
| Generated Output | 1,500 tokens |

Models:
- **LLM**: `qwen3:8b` (Ollama)
- **Embeddings**: `BAAI/bge-small-en-v1.5` (384-dim)
- **Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2`

---

## 🧪 Testing

Run the non-live test suite:

```bash
uv run --no-sync pytest -q -m "not live"
```

---

## 🤝 Contributing

We welcome contributions! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

Please follow the existing code style and include tests for new features.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

## 🙌 Support

If you find Local RAG Document Assistant useful, please:

- ⭐ **Star** this repository
- 🍴 **Fork** it for your own projects
- 🐛 **Report bugs** via GitHub Issues
- 💬 **Join discussions** in GitHub Discussions

---

*Built with ❤️ for privacy-conscious AI. Your documents, your data, your machine.*
