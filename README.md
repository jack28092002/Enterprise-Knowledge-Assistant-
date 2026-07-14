# Enterprise Knowledge Assistant

A production-style RAG (Retrieval-Augmented Generation) pipeline that lets
users ask natural-language questions over private documents and receive
**grounded, cited answers** — backed by the exact source chunk, not the
LLM's training memory.

> **Status:** All core milestones complete (M0–M5). M6 Bedrock plug-in is
> the next optional extension.

---

## What It Does

```
POST /ingest  →  load PDFs + Markdown  →  chunk  →  embed  →  store in LanceDB
POST /query   →  embed question  →  retrieve top-K chunks  →  generate grounded answer
```

Every answer includes numbered citations `[1] policy.pdf p.2` so the user
can trace each claim back to the exact page.

---

## Architecture

```
User question (POST /query)
        │
        ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────────┐
│  FastAPI  /query │───▶│    Retriever     │───▶│  Answer Generator   │
│  /ingest /health │    │  LanceDB search  │    │  Ollama llama3.2:3b │
└─────────────────┘    └──────────────────┘    └─────────────────────┘
                                ▲                          ▲
                        embeddings                     prompt
                                │                          │
                       ┌────────────────┐       ┌──────────────────┐
                       │  HuggingFace   │       │  build_prompt()  │
                       │  MiniLM-L6-v2  │       │  [1][2][3] blocks│
                       │  384-dim, CPU  │       └──────────────────┘
                       └────────────────┘
                                ▲
                       ┌────────────────┐
                       │   Ingestion    │
                       │  load → chunk  │
                       │  embed → store │
                       └────────────────┘
                                ▲
                       ┌────────────────┐
                       │  data/raw/     │
                       │  *.pdf  *.md   │
                       └────────────────┘
```

Full C4 diagrams (Level 1 + Level 2) are in [ARCHITECTURE.md](./ARCHITECTURE.md).

---

## Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | Industry standard for AI/ML |
| Package manager | `uv` | 10–100x faster than pip, deterministic lockfile |
| API | FastAPI | Auto-docs, Pydantic validation, plays to web-dev background |
| Vector DB | LanceDB | Only local vector DB with Python 3.14 Windows pre-built wheels |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` | 384-dim, free, CPU, ~90MB |
| LLM | Ollama `llama3.2:3b` | Free, local, no API key needed |
| LLM alt | AWS Bedrock (M6, pluggable) | Same interface, cloud provider |
| Testing | pytest + pytest-cov | 147 tests, 90%+ coverage |
| Code quality | ruff + black + mypy | Zero-compromise quality from day one |

---

## Getting Started

### Prerequisites

| Tool | Version | Install |
|---|---|---|
| Python | 3.11+ | [python.org](https://www.python.org/downloads/) |
| uv | latest | `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"` |
| Ollama | latest | [ollama.com/download](https://ollama.com/download) |
| Git | any | [git-scm.com](https://git-scm.com/) |

Pull the LLM model (one-time, ~2GB):
```bash
ollama pull llama3.2:3b
```

### 1 — Clone and install

```bash
git clone <repo-url>
cd enterprise-knowledge-assistant
uv sync
```

### 2 — Configure environment

```bash
cp .env.example .env
```

The defaults work out of the box with Ollama running locally.
Edit `.env` only to change the model, chunk size, or switch to Bedrock.

> Never commit `.env` — it is gitignored. Secrets stay there, never in code.

### 3 — Add your documents

Drop PDF or Markdown files into `data/raw/`:

```
data/raw/
├── employee-handbook.pdf
├── product-manual.pdf
└── faq.md
```

A sample policy document is already included at `data/raw/sample.md`
for immediate testing.

### 4 — Start the server

```bash
uv run uvicorn eka.api.main:app --reload
```

Server starts at **http://localhost:8000**

| URL | What you get |
|---|---|
| http://localhost:8000/docs | Interactive Swagger UI — try the API in the browser |
| http://localhost:8000/health | Health check |
| http://localhost:8000/redoc | ReDoc API reference |

### 5 — Ingest your documents

```bash
curl -X POST http://localhost:8000/ingest
```

Expected response:
```json
{
  "message": "Ingested 1 document(s) → 12 chunks embedded and stored in LanceDB.",
  "documents_processed": 1,
  "chunks_created": 12
}
```

### 6 — Ask a question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the return policy for enterprise licenses?"}'
```

Expected response shape:
```json
{
  "question": "What is the return policy for enterprise licenses?",
  "answer": "Enterprise license holders have an extended return window of 60 days [1]...",
  "sources": [
    {
      "filename": "sample.md",
      "page": 0,
      "chunk_index": 2,
      "relevance_score": 0.89,
      "content": "Enterprise license holders have an extended return window..."
    }
  ]
}
```

### 7 — Evaluate pipeline quality

```bash
# Retrieval-only eval (fast, ~1s, no LLM needed):
uv run python -m eka.evaluation.run

# Full eval including answer faithfulness (Ollama must be running):
uv run python -m eka.evaluation.run --with-llm
```

Sample output:
```
  ══════════════════════════════════════════════════════════════════
  RETRIEVAL EVALUATION
  ══════════════════════════════════════════════════════════════════

  ✓  What is the return window for standard customers?
  ✓  How long does it take to process a refund?
  ✓  What is the return policy for enterprise license holders?
  ...

  ─────────────────────────────────────────────────────────────────
  Retrieval Hit Rate: 87.5%  (7/8 questions retrieved the expected source)
  ─────────────────────────────────────────────────────────────────
```

### 8 — Run tests

```bash
# Fast tests (no real model calls):
uv run pytest tests/ -m "not slow" -v

# All tests including real Ollama + HuggingFace model:
uv run pytest tests/ -v
```

### 9 — Code quality checks

```bash
uv run ruff check src/     # linting
uv run black --check src/  # formatting
uv run mypy src/eka/       # type checking
```

---

## Project Structure

```
enterprise-knowledge-assistant/
├── src/eka/
│   ├── config.py              # All settings via pydantic-settings (env-var driven)
│   ├── api/
│   │   ├── main.py            # FastAPI app, lifespan handler
│   │   ├── routes.py          # /health, /ingest, /query + factory functions
│   │   └── schemas.py         # Pydantic request/response models
│   ├── ingestion/
│   │   ├── models.py          # RawDocument, DocumentChunk dataclasses
│   │   ├── loader.py          # PDF (pypdf) + Markdown loader
│   │   ├── chunker.py         # RecursiveCharacterTextSplitter (512/50)
│   │   └── pipeline.py        # Orchestrates load → chunk → embed → store
│   ├── embedding/
│   │   ├── base.py            # EmbeddingProvider ABC
│   │   └── huggingface.py     # all-MiniLM-L6-v2 (384-dim, CPU, free)
│   ├── retrieval/
│   │   ├── models.py          # RetrievedChunk dataclass
│   │   ├── vector_store.py    # LanceDB: upsert, search, count, reset
│   │   └── retriever.py       # Embed → search → score → sort → top_k
│   ├── generation/
│   │   ├── base.py            # LLMProvider ABC
│   │   ├── prompt.py          # build_prompt() pure function ([1][2] blocks)
│   │   ├── ollama.py          # OllamaProvider (httpx, LLMError)
│   │   └── generator.py       # AnswerGenerator + AnswerResult
│   └── evaluation/
│       ├── models.py          # QAPair, RetrievalReport, FaithfulnessReport
│       ├── evaluator.py       # Retrieval hit rate + faithfulness scoring
│       └── run.py             # CLI: python -m eka.evaluation.run
│
├── tests/
│   ├── unit/                  # Fast, no I/O, mocked dependencies
│   └── integration/           # Real LanceDB, real files, patched LLM/embedder
│
├── data/
│   ├── raw/                   # Drop your documents here
│   │   └── sample.md          # Included sample policy document
│   └── vectordb/              # LanceDB index (created at runtime, gitignored)
│
├── evaluation/
│   └── test_qa_pairs.json     # 8 ground-truth Q&A pairs for eval
│
├── docs/
│   ├── QUESTIONS_AND_ANSWERS.md  # Interview prep sheet
│   └── adr/                      # Architecture Decision Records (001–004)
│
├── ARCHITECTURE.md            # C4 diagrams, component reference, data flow
├── .env.example               # Config template — copy to .env
├── .pre-commit-config.yaml    # ruff + black + file hygiene on every commit
└── pyproject.toml             # uv + ruff + black + mypy + pytest config
```

---

## Key Design Decisions

**Pluggable providers behind interfaces**
`EmbeddingProvider` and `LLMProvider` are abstract base classes. Every
component depends on the interface, not the implementation. Swapping
HuggingFace → Bedrock Titan or Ollama → Bedrock Claude requires one new
class and one environment variable change. Zero other code changes.

**Module-level factories for testability**
`build_retriever()`, `build_generator()`, and `build_pipeline()` are defined
at module level in `routes.py`. Any test can patch them in one line with
`patch("eka.api.routes.build_retriever")` — no DI framework needed.

**Idempotent ingestion**
LanceDB chunk IDs follow the format `{source}_{page}_{chunk_index}`.
Calling `POST /ingest` twice on the same documents overwrites existing
chunks rather than creating duplicates.

**Separation of retrieval and faithfulness evaluation**
Retrieval hit rate runs in ~1 second with no LLM. This means you can
detect embedding/chunking regressions immediately without an LLM call.
Faithfulness scoring is opt-in (`--with-llm`) for when you need to
measure answer quality.

**Why LanceDB instead of ChromaDB**
ChromaDB's `chroma-hnswlib` dependency requires Microsoft C++ Build Tools
to compile from source. Python 3.14 on Windows has no pre-built wheel.
LanceDB ships pre-built wheels for Python 3.14 on Windows. Documented in
[ADR-004](docs/adr/004-vector-store-lancedb.md).

---

## Milestone History

| Milestone | Description | Status |
|---|---|---|
| M0 | Project scaffold, FastAPI health endpoint, tooling (uv/ruff/black/mypy/pre-commit) | ✅ |
| M1 | Document ingestion: PDF + Markdown loader, RecursiveCharacterTextSplitter | ✅ |
| M2 | Embedding + vector indexing: HuggingFace MiniLM-L6-v2, LanceDB upsert | ✅ |
| M3 | Retrieval: cosine similarity search, `POST /query` returns ranked chunks | ✅ |
| M4 | Generation + citations: Ollama Llama3.2, numbered prompt template, grounded answers | ✅ |
| M5 | Evaluation: retrieval hit rate + faithfulness scoring, CLI eval runner | ✅ |
| M6 | AWS Bedrock plug-in (Titan Embeddings + Claude) | 🔜 Optional |

---

## Further Reading

- [ARCHITECTURE.md](./ARCHITECTURE.md) — C4 diagrams, component reference, scaling notes
- [docs/QUESTIONS_AND_ANSWERS.md](./docs/QUESTIONS_AND_ANSWERS.md) — Interview prep sheet
- [docs/adr/](./docs/adr/) — Architecture Decision Records
- [evaluation/test_qa_pairs.json](./evaluation/test_qa_pairs.json) — Ground-truth eval pairs

---

## License

MIT
