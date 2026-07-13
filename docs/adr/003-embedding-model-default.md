# ADR 003 — Default Embedding Model: all-MiniLM-L6-v2

## Status
Accepted

## Context
We need an embedding model to convert text chunks into vectors.
Options: OpenAI ada-002 (paid API), HuggingFace sentence-transformers (free/local),
AWS Bedrock Titan Embeddings (paid, cloud).

## Decision
Use **sentence-transformers/all-MiniLM-L6-v2** (HuggingFace) as the local default.

## Rationale
- Completely free and runs locally — no API key required for development
- 384-dimension vectors: small enough to be fast, large enough for good retrieval quality
- Well-benchmarked on semantic similarity tasks; standard baseline in RAG literature
- The pluggable EmbeddingProvider interface means swapping to Bedrock Titan is a
  one-class change (M6 milestone)

## Consequences
- First run downloads ~90MB model weights (cached after that)
- Embedding quality is lower than larger models; acceptable for a demo/interview project
- Inference is CPU-only on a laptop without a GPU — still fast enough for small corpora
