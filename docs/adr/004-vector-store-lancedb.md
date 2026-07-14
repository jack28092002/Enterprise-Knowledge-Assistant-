# ADR 004 — Vector Store Implementation: LanceDB (replacing ChromaDB)

## Status
Accepted

## Context
ChromaDB was the original choice (ADR-001). During M2 implementation on Windows
with Python 3.14, ChromaDB failed to install because its dependency `chroma-hnswlib`
requires Microsoft Visual C++ Build Tools to compile from source. Pre-built wheels
for `chroma-hnswlib` are only available up to Python 3.12.

Similarly, `faiss-cpu` pre-built wheels are only available up to Python 3.12.

The project runs Python 3.14 (the latest stable release as of July 2026).

## Decision
Replace ChromaDB with **LanceDB** as the vector store implementation.

## Rationale
- LanceDB installs cleanly on Python 3.14 / Windows — no C compiler required
- Persists to disk automatically (Apache Lance columnar format)
- Supports vector similarity search, metadata filtering, and full-text search
- Pure-Python + Rust (pre-compiled wheels available for all platforms)
- The `VectorStore` abstraction in `src/eka/retrieval/vector_store.py` means
  the ingestion pipeline, retriever, and API layer are completely unaffected —
  only the store implementation changes

## Consequences
- LanceDB uses a different on-disk format than ChromaDB (Lance files vs SQLite)
- Interview answer updated: "I chose LanceDB because it's the only major local
  vector DB with Python 3.14 Windows support. The interface I built means swapping
  back to ChromaDB (or to Pinecone) is a one-class change."
- ADR-001 still describes the reasoning for local-first; this ADR only changes
  the implementation, not the architectural intent
