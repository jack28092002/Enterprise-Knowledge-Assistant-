# Enterprise Knowledge Assistant

A RAG (Retrieval-Augmented Generation) pipeline that lets users ask natural-language
questions over private documents — PDFs, markdown files — and get grounded, cited answers
instead of relying on the LLM's raw memory.

> **Status:** M0 Foundation complete. Ingestion, retrieval, and generation coming in M1–M4.

---

## The Problem It Solves

Internal documents — policy manuals, product guides, HR handbooks — sit in PDFs that no
one reads fully. Employees waste time searching or ask colleagues for answers that are
already written down. Standard LLMs can't help because they don't know your private
documents, and they hallucinate when forced to guess.

**This pipeline ingests your documents, indexes them locally, and returns answers with
the exact source chunk cited** — so every answer is traceable and verifiable.

---

## Architecture Overview

```
User question (HTTP)
        │
        ▼
┌───────────────┐     ┌─────────────────┐     ┌──────────────────┐
│  FastAPI API  │────▶│ Retrieval Engine │────▶│ Answer Generator │
│  POST /query  │     │  ChromaDB search │     │  Ollama / Bedrock│
└───────────────┘     └─────────────────┘     └──────────────────┘
                               ▲
                               │ embeddings
                       ┌───────────────┐
                       │   Ingestion   │
                       │  Pipeline     │
                       │  PDF/Markdown │
                       │  → chunk      │
                       │  → embed      │
                       │  → store      │
                       └───────────────┘
```

Full C4 diagrams (Level 1 + Level 2) are in [ARCHITECTURE.md](./ARCHITECTURE.md).

---

## Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | Industry standard for AI/ML |
| Package manager | uv | Fastest Python package manager; deterministic lockfile |
| API | FastAPI | Async, auto-docs, leverages web-dev background |
| Vector DB | ChromaDB | Local, persistent, simple Python API |
| Embeddings (default) | HuggingFace all-MiniLM-L6-v2 | Free, local, no API key |
| LLM (default) | Ollama llama3.2:3b | Free, local, no API key |
| Embeddings/LLM (alt) | AWS Bedrock | Titan Embeddings + Claude — pluggable swap |
| Testing | pytest + pytest-cov | Industry standard |
| Code quality | ruff + black + mypy | Zero-compromise quality from day one |

---

## Getting Started

### Prerequisites

Make sure these are installed before you begin:

| Tool | Version | Check |
|---|---|---|
| Python | 3.11+ | `python --version` |
| uv | latest | `uv --version` |
| Ollama | latest | `ollama --version` |
| Git | any | `git --version` |

Ollama model (download once, ~2GB):
```bash
ollama pull llama3.2:3b
```

### 1 — Clone the repository

```bash
git clone <repo-url>
cd "enterprise-knowledge-assistant"
```

### 2 — Install dependencies

```bash
uv sync
```

This creates a `.venv` folder and installs all pinned dependencies in one command.
No manual `pip install`, no virtualenv activation needed.

### 3 — Configure environment

```bash
cp .env.example .env
```

The defaults in `.env.example` work out of the box with Ollama running locally.
Only edit `.env` if you want to change the model, chunk size, or switch to AWS Bedrock.

> **Never commit `.env`** — it is gitignored. Real secrets go there, never in code.

### 4 — Start the API server

```bash
uv run uvicorn eka.api.main:app --reload
```

The server starts at **http://localhost:8000**

- Swagger UI (interactive docs): http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- Health check: http://localhost:8000/health

### 5 — Verify it works

```bash
# In a separate terminal:
curl http://localhost:8000/health
```

Expected response:
```json
{"status": "ok", "version": "0.1.0", "environment": "development"}
```

### 6 — Run the test suite

```bash
uv run pytest tests/ -v
```

Expected: all tests pass, coverage report printed.

### 7 — Run code quality checks

```bash
uv run ruff check src/     # linting
uv run black --check src/  # formatting
uv run mypy src/           # type checking
```

All three should exit with no errors.

---

## Project Structure

```
enterprise-knowledge-assistant/
├── src/eka/                  # Main package
│   ├── config.py             # All settings (env vars via pydantic-settings)
│   ├── api/                  # FastAPI app, routes, schemas
│   ├── ingestion/            # Document loaders + chunking (M1)
│   ├── embedding/            # Pluggable embedding providers (M2)
│   ├── retrieval/            # ChromaDB similarity search (M3)
│   ├── generation/           # Prompt templates + LLM providers (M4)
│   └── evaluation/           # RAG quality scoring (M5)
├── tests/
│   ├── unit/                 # Fast, no I/O, mock everything external
│   └── integration/          # Real ChromaDB, real embedding model
├── data/
│   ├── raw/                  # Drop your PDFs / markdown files here
│   └── processed/            # Intermediate cache (gitignored)
├── evaluation/
│   └── test_qa_pairs.json    # Ground-truth Q&A for eval runs
├── docs/
│   └── adr/                  # Architecture Decision Records
├── .env.example              # Config template — copy to .env
├── .pre-commit-config.yaml   # Git hooks: ruff + black on every commit
└── pyproject.toml            # Dependencies + tool config (uv, ruff, black, mypy)
```

---

## Development Workflow

```bash
# Install pre-commit hooks (one-time, after cloning)
uv run pre-commit install

# Run all checks before committing
uv run ruff check src/ && uv run black --check src/ && uv run mypy src/

# Run tests with coverage
uv run pytest tests/ -v

# Start dev server with hot-reload
uv run uvicorn eka.api.main:app --reload
```

---

## Milestones

| # | Name | Status |
|---|---|---|
| M0 | Foundation — scaffold, config, FastAPI, tooling | ✅ Complete |
| M1 | Ingestion & Chunking — PDF/markdown loader, text splitter | 🔜 Next |
| M2 | Embedding & Indexing — HuggingFace embeddings, ChromaDB | 🔜 |
| M3 | Retrieval — similarity search, top-K, source metadata | 🔜 |
| M4 | Generation & Citations — prompt, Ollama, `/query` endpoint live | 🔜 |
| M5 | Evaluation — faithfulness + relevance scoring | 🔜 |
| M6 | AWS Bedrock plug-in — same interface, cloud provider | 🔜 |
| M7 | Docs & Polish — ARCHITECTURE.md, ADRs, Q&A prep | 🔜 |

---

## Key Design Decisions

**Why local-first (Ollama + ChromaDB)?**
Zero API cost during development. The provider interfaces are designed so swapping to
AWS Bedrock is a one-line config change — no code changes required.

**Why `src/` layout?**
Prevents accidental imports of the un-installed package during testing. Modern Python
packaging best practice.

**Why pin exact dependency versions?**
LangChain and FastAPI have had breaking changes between minor versions. Pinning ensures
a clean clone always works, on any machine, on any day.

---

## License

MIT
