# ADR 002 — Orchestration Framework: LangChain

## Status
Accepted

## Context
We need an orchestration framework to wire together document loaders, text splitters,
embedding models, vector stores, and LLM chains.
The main candidates were LangChain and LlamaIndex.

## Decision
Use **LangChain** as the orchestration framework.

## Rationale
- Richer ecosystem of document loaders (PDF, markdown, web) out of the box
- More recognisable in interviews and job descriptions as of 2025
- Better community documentation and Stack Overflow coverage for a beginner
- LlamaIndex is excellent for complex index structures, but that power isn't needed here

## Consequences
- LangChain has had breaking API changes between minor versions — all dependencies
  are pinned exactly in pyproject.toml to prevent surprises
- LangChain abstractions are used lightly; core logic stays in our own modules
  so swapping orchestrators in future is feasible
