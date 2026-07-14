# Spec: M2 — Embedding & Indexing

## What is this milestone?
M2 adds the second and third steps to the RAG pipeline: embedding and vector storage.
After M2, `POST /ingest` does the full job: load → chunk → embed → store.
The output is a persistent ChromaDB collection on disk that M3 (retrieval) can query.

## Plain-English Explanation of Key Concepts

**What is an embedding?**
An embedding is a list of numbers (a vector) that represents the *meaning* of a piece
of text. Texts with similar meaning produce vectors that are close together in
high-dimensional space. This is what allows similarity search to work — "What is the
return policy?" and "How do I return a product?" will produce similar vectors even
though they share no words.

**What is all-MiniLM-L6-v2?**
A sentence-transformers model from HuggingFace. It converts text into 384-dimensional
vectors. It's small (~90MB), fast on CPU, free to use, and well-benchmarked for
semantic similarity. Good enough for a demo; swappable for a larger model via the
EmbeddingProvider interface.

**What is ChromaDB?**
A local vector database. It stores (text, embedding, metadata) tuples and supports
similarity search. It persists to disk automatically — no server required, no config
files. When you restart the app, the index is still there.

**What is a collection?**
ChromaDB organises documents into named collections (like a table in SQL). We use one
collection (`eka_documents` by default). Each item in the collection has:
- `id`: unique string (we use `{source}_{page}_{chunk_index}`)
- `document`: the chunk text
- `embedding`: the 384-dim vector
- `metadata`: `{"source": ..., "page": ..., "chunk_index": ...}`

**Why upsert not insert?**
Upsert = insert if new, update if the id already exists. This makes re-ingestion
idempotent — running `POST /ingest` twice on the same documents doesn't create
duplicates.

---

## User Stories

- US-01: As a developer, I want `POST /ingest` to embed chunks and persist them to
  ChromaDB so that retrieval can work end-to-end in M3.
- US-02: As a developer, I want to swap the embedding model via an environment variable
  without touching any code.
- US-03: As a developer, I want re-ingestion to be safe — calling `/ingest` twice
  must not create duplicate entries in the vector store.
- US-04: As a developer, I want the vector store to survive server restarts — data
  persists to disk at `VECTOR_DB_PATH`.

---

## Acceptance Criteria

| # | Criterion | How to verify |
|---|---|---|
| AC-01 | `HuggingFaceEmbedder.embed(texts)` returns a list of float vectors, one per input text | Unit test: embed 3 strings, assert len == 3, each item is list[float] |
| AC-02 | All returned vectors have the same dimension (384 for all-MiniLM-L6-v2) | Unit test: assert all `len(v) == 384` |
| AC-03 | `HuggingFaceEmbedder` implements the `EmbeddingProvider` abstract interface | isinstance check |
| AC-04 | `VectorStore.upsert(chunks, embeddings)` stores items in ChromaDB without error | Integration test: upsert then query, assert count > 0 |
| AC-05 | Re-upserting the same chunks does not create duplicates (idempotent) | Integration test: upsert twice, assert collection count unchanged |
| AC-06 | `VectorStore` uses chunk id format `{source}_{page}_{chunk_index}` | Unit test: inspect generated ids |
| AC-07 | `POST /ingest` with real documents returns `chunks_created > 0` | Integration test via TestClient with a real markdown file |
| AC-08 | ChromaDB collection persists to `VECTOR_DB_PATH` on disk | Integration test: create store, close, reopen at same path, assert data present |
| AC-09 | All existing M0 + M1 tests still pass | `uv run pytest` exits 0 |

---

## Out of Scope for M2
- No similarity search / retrieval (M3)
- No AWS Bedrock embedding provider (M6)
- No hybrid retrieval / BM25 (mentioned in Phase 0 as optional)
- No streaming ingestion or background tasks
