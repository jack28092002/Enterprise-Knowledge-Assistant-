# ADR 001 — Vector Store Choice: ChromaDB

## Status
Accepted

## Context
We need a local vector store to persist document embeddings and run similarity search.
The main candidates were FAISS and ChromaDB.

## Decision
Use **ChromaDB** as the default vector store.

## Rationale
- Python-native API with a simple client interface — less boilerplate than FAISS
- Persistent by default (no manual serialisation needed)
- Built-in metadata filtering — useful for source attribution (FR-08)
- Easier to explain and demo in an interview context
- FAISS has better raw performance at scale, but requires manual index serialisation;
  that complexity is not justified for a dev/demo project

## Consequences
- ChromaDB adds a local SQLite dependency (managed automatically)
- If this project scales to millions of documents, migration to FAISS or a managed
  vector DB (Pinecone, Weaviate) is a one-class change due to the retriever abstraction
