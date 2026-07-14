# Architecture — Enterprise Knowledge Assistant

## Overview

A RAG (Retrieval-Augmented Generation) pipeline that answers natural-language
questions over private documents with grounded, cited responses.

The system is structured as a set of independently-testable layers, each with a
clean interface. Adding a new embedding model, swapping the vector store, or
plugging in AWS Bedrock requires changing exactly one class.

---

## C4 Level 1 — System Context

```mermaid
C4Context
    title System Context — Enterprise Knowledge Assistant

    Person(user, "Employee (Maya)", "Asks questions about internal documents via API or browser")

    System(eka, "Enterprise Knowledge Assistant", "Ingests private documents and answers natural-language questions with grounded, cited answers")

    System_Ext(ollama, "Ollama (local)", "Runs open-source LLMs locally — llama3.2:3b by default")
    System_Ext(hf, "HuggingFace (local)", "Provides sentence-transformers/all-MiniLM-L6-v2 embedding model")
    System_Ext(docs, "Document Store", "PDF and Markdown files on local disk (data/raw/)")

    Rel(user, eka, "POST /ingest, POST /query, GET /health", "HTTP/JSON")
    Rel(eka, ollama, "POST /api/generate", "HTTP — prompt in, answer text out")
    Rel(eka, hf, "SentenceTransformer.encode()", "In-process — texts in, 384-dim vectors out")
    Rel(docs, eka, "Read on /ingest", "Local filesystem")
```

---

## C4 Level 2 — Containers

```mermaid
C4Container
    title Container Diagram — Enterprise Knowledge Assistant

    Person(user, "Employee", "Asks questions")

    Container_Boundary(eka, "Enterprise Knowledge Assistant") {

        Container(api, "FastAPI App", "Python / FastAPI", "HTTP endpoints: GET /health, POST /ingest, POST /query. Auto-generates OpenAPI docs at /docs.")

        Container(ingestion, "Ingestion Pipeline", "Python module", "load_directory() → chunk() → embed() → upsert(). Triggered by POST /ingest. Idempotent via LanceDB upsert.")

        Container(retriever, "Retriever", "Python module", "Embeds query → searches LanceDB for top-K chunks → returns RetrievedChunk list sorted by score.")

        Container(generator, "Answer Generator", "Python module", "build_prompt() injects numbered context blocks → OllamaProvider.generate() → AnswerResult with sources.")

        Container(evaluator, "Evaluator", "Python module", "Retrieval hit rate + faithfulness keyword scoring against ground-truth Q&A pairs. CLI: python -m eka.evaluation.run")

        ContainerDb(vectordb, "LanceDB", "Local vector store (Lance columnar format)", "Persists chunk text + 384-dim embeddings + metadata. Supports cosine similarity search.")

        ContainerDb(docstore, "Raw Documents", "Local filesystem (data/raw/)", "PDF and Markdown files. Loaded and parsed on each /ingest call.")
    }

    System_Ext(ollama, "Ollama", "Local LLM server")
    System_Ext(hf, "HuggingFace Model", "all-MiniLM-L6-v2 (in-process)")

    Rel(user, api, "POST /ingest, POST /query", "HTTPS/JSON")
    Rel(api, ingestion, "build_pipeline().run(data_dir)")
    Rel(api, retriever, "build_retriever().search(question, top_k)")
    Rel(api, generator, "build_generator().generate(question, chunks)")
    Rel(ingestion, vectordb, "VectorStore.upsert(chunks, embeddings)")
    Rel(ingestion, hf, "HuggingFaceEmbedder.embed(texts)")
    Rel(ingestion, docstore, "DocumentLoader.load_directory()")
    Rel(retriever, vectordb, "VectorStore.search(query_vector, top_k)")
    Rel(retriever, hf, "HuggingFaceEmbedder.embed([question])")
    Rel(generator, ollama, "OllamaProvider.generate(prompt)")
    Rel(evaluator, retriever, "Retriever.search() for each QAPair")
```

---

## Layer-by-Layer Component Reference

### API Layer (`src/eka/api/`)

| File | Responsibility |
|---|---|
| `main.py` | FastAPI app instance, lifespan handler, router registration |
| `routes.py` | Route handlers + module-level factories (`build_retriever`, `build_generator`, `build_pipeline`) |
| `schemas.py` | Pydantic request/response models (`QueryRequest`, `QueryResponse`, `SourceReference`, `IngestResponse`, `HealthResponse`) |

**Design note:** Factories are at module level (not inside handlers) so integration tests can patch them in one line without a DI framework.

---

### Ingestion Pipeline (`src/eka/ingestion/`)

```
DocumentLoader          DocumentChunker         IngestionPipeline
   load_pdf()      →       chunk()         →       run(data_dir)
   load_markdown()         chunk_many()            build_pipeline()
   load_directory()
```

| File | Responsibility |
|---|---|
| `models.py` | `RawDocument`, `DocumentChunk` dataclasses — zero deps |
| `loader.py` | PDF (one `RawDocument` per page via `pypdf`), Markdown (whole file), graceful error handling |
| `chunker.py` | `RecursiveCharacterTextSplitter`: paragraph → sentence → word → char; 512-char chunks / 50-char overlap |
| `pipeline.py` | Orchestrates load → chunk → embed → store; `persist=False` for test-only mode |

**Chunk size rationale:** 512 characters ≈ 128 tokens — within the 256-token optimal input range of `all-MiniLM-L6-v2`. 50-char overlap prevents meaning loss at boundaries. Both values are env-var configurable.

---

### Embedding (`src/eka/embedding/`)

| File | Responsibility |
|---|---|
| `base.py` | `EmbeddingProvider` ABC: `embed(texts) → list[list[float]]`, `dimension` property |
| `huggingface.py` | `HuggingFaceEmbedder`: `all-MiniLM-L6-v2`, 384-dim, CPU, free, ~90MB model |
| `bedrock.py` | Stub — Bedrock Titan Embeddings implementation (M6) |

**Pluggability:** `HuggingFaceEmbedder` → `BedrockEmbedder` requires changing one env var (`EMBEDDING_PROVIDER=bedrock`). The pipeline and retriever never import either implementation directly.

---

### Retrieval (`src/eka/retrieval/`)

| File | Responsibility |
|---|---|
| `models.py` | `RetrievedChunk` dataclass — contract between Retriever and Generator |
| `vector_store.py` | `VectorStore`: LanceDB `upsert()`, `search()`, `count()`, `reset()`. Deterministic IDs: `{source}_{page}_{chunk_index}` |
| `retriever.py` | `Retriever`: embed query → `VectorStore.search()` → `RetrievedChunk` → score (1−distance) → sort → cap at top_k |

**Score formula:** `score = 1 - cosine_distance`. LanceDB returns distance in [0, 2]; we clamp to [0, 1] before inverting so the API always exposes a score in [0, 1] where 1.0 = identical meaning.

---

### Generation (`src/eka/generation/`)

| File | Responsibility |
|---|---|
| `base.py` | `LLMProvider` ABC: `generate(prompt) → str` |
| `prompt.py` | `build_prompt()` pure function: numbered `[1][2]` citation blocks, grounding instruction, source/page/score metadata per block |
| `ollama.py` | `OllamaProvider`: `httpx` POST to `/api/generate`, `stream=False`, `LLMError` for connection/timeout/HTTP failures |
| `bedrock.py` | Stub — Bedrock Claude/Titan Text implementation (M6) |
| `generator.py` | `AnswerGenerator`: `build_prompt()` → `llm.generate()` → `AnswerResult` |

**Prompt design:** The grounding instruction comes first (before context), which research shows reduces context-ignoring behaviour. Each context block is labelled `[N]` so the LLM can cite sources in its answer.

---

### Evaluation (`src/eka/evaluation/`)

| File | Responsibility |
|---|---|
| `models.py` | `QAPair`, `RetrievalReport`, `FaithfulnessReport` dataclasses |
| `evaluator.py` | `Evaluator.evaluate_retrieval()` (hit rate, no LLM) + `evaluate_faithfulness()` (keyword scoring) |
| `run.py` | CLI entry point: `python -m eka.evaluation.run [--with-llm]` |

**Evaluation strategy:**
- Retrieval hit rate: does the expected source appear in top-K chunks? Runs in ~1s with no LLM. Catches embedding/chunking regressions immediately.
- Faithfulness: do expected key phrases appear in the generated answer? Case-insensitive keyword matching — reproducible, no external judge model needed.

---

## Data Flow — POST /query

```
User question
      │
      ▼
  [1] HuggingFaceEmbedder.embed([question])
      → 384-dim query vector
      │
      ▼
  [2] VectorStore.search(query_vector, top_k=4)
      → top-K rows sorted by cosine distance
      │
      ▼
  [3] Retriever converts to RetrievedChunk list
      → score = 1 - distance, sorted descending
      │
      ▼
  [4] build_prompt(question, chunks)
      → numbered [1][2][3] context blocks + question
      │
      ▼
  [5] OllamaProvider.generate(prompt)
      → llama3.2:3b answer text (cites [1], [2], ...)
      │
      ▼
  [6] QueryResponse(answer, sources=[SourceReference...])
      → HTTP 200 JSON
```

---

## Configuration Reference

All values are read from environment variables (`.env` file or shell).
See `.env.example` for the full list. Key tunables:

| Variable | Default | Effect |
|---|---|---|
| `CHUNK_SIZE` | 512 | Max chars per chunk. Lower = more precise retrieval, higher = more context per chunk. |
| `CHUNK_OVERLAP` | 50 | Overlap between chunks. Prevents meaning loss at boundaries. |
| `RETRIEVAL_TOP_K` | 4 | Chunks injected into prompt. Higher = more context but larger prompt. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Swap to a larger model for better retrieval quality. |
| `LLM_MODEL` | `llama3.2:3b` | Ollama model name. `llama3.2:3b` is fastest on CPU without GPU. |
| `LLM_TIMEOUT` | 120 | Seconds before Ollama request times out. Raise for larger models. |

---

## Scaling Considerations

*(Not built — mentioned for interview preparedness)*

| Current (local) | Production path |
|---|---|
| LanceDB on local disk | Pinecone / Weaviate / pgvector — change `VectorStore` class only |
| Ollama on laptop CPU | AWS Bedrock Claude / OpenAI — change `LLMProvider` class only |
| HuggingFace in-process | Bedrock Titan / OpenAI Ada — change `EmbeddingProvider` class only |
| Single-machine ingestion | Async workers (Celery / AWS Lambda) calling the same `IngestionPipeline.run()` |
| No auth | FastAPI dependency injection for API key / JWT — routes unchanged |

---

## ADR Index

| ADR | Decision | Status |
|---|---|---|
| [001](docs/adr/001-vector-store-choice.md) | ChromaDB as vector store (original intent) | Superseded by ADR-004 |
| [002](docs/adr/002-orchestration-framework.md) | LangChain for orchestration | Accepted |
| [003](docs/adr/003-embedding-model-default.md) | `all-MiniLM-L6-v2` as default embedding model | Accepted |
| [004](docs/adr/004-vector-store-lancedb.md) | LanceDB replaces ChromaDB (Python 3.14 / Windows MSVC constraint) | Accepted |
