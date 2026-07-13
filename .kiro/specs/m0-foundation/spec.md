# Spec: M0 — Foundation

## What is this milestone?
M0 is the skeleton of the entire project. No RAG logic yet — just the scaffolding that every future milestone builds on.
When M0 is done, a new developer can clone the repo, run `uv sync`, and have a running FastAPI server with proper tooling, config, and project structure in place.

## User Stories
- US-01: As a developer, I want `uv sync` to install all dependencies so I can start working immediately.
- US-02: As a developer, I want all secrets loaded from environment variables so I never commit credentials.
- US-03: As a developer, I want `GET /health` to return `{"status": "ok"}` so I can confirm the server is up.
- US-04: As a developer, I want pre-commit hooks to enforce formatting/linting before every commit.
- US-05: As a developer (or interviewer), I want a folder structure that makes the architecture readable from the file tree alone.

## Acceptance Criteria
| # | Criterion |
|---|---|
| AC-01 | `uv sync` completes with no errors |
| AC-02 | `uv run python --version` shows 3.11+ |
| AC-03 | `GET /health` returns `{"status": "ok"}` with HTTP 200 |
| AC-04 | `uv run pytest tests/` exits 0 |
| AC-05 | `uv run ruff check src/` exits 0 |
| AC-06 | `uv run mypy src/` exits 0 |
| AC-07 | `uv run black --check src/` exits 0 |
| AC-08 | `.env` is in `.gitignore`; `.env.example` is committed |
| AC-09 | Pre-commit hooks run ruff + black on `git commit` |
| AC-10 | Full folder structure exists with `__init__.py` in every package |
| AC-11 | `from eka.config import settings` works and exposes all config vars |

## Out of Scope
- No document loading, embeddings, vector store, or LLM calls
- No `/ingest` or `/query` endpoints
- No Streamlit frontend
- No evaluation logic
