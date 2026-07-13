# Plan: M0 — Foundation

## Implementation Order

### Step 1 — Initialize uv project
- Run `uv init` to create `pyproject.toml`
- Configure Python version to 3.11+
- Add all M0 dependencies

### Step 2 — Folder structure
Create the full `src/eka/` package tree with `__init__.py` files in every subdirectory.
Mirrors the Phase 0 architecture exactly.

### Step 3 — Config system
- File: `src/eka/config.py`
- Uses `pydantic-settings` to read from environment variables
- Variables: APP_ENV, LOG_LEVEL, VECTOR_DB_PATH, EMBEDDING_MODEL, LLM_MODEL, LLM_PROVIDER
- All have sensible defaults so the app runs without any `.env` file during development

### Step 4 — FastAPI app
- File: `src/eka/api/main.py` — creates the FastAPI app instance
- File: `src/eka/api/routes.py` — defines `GET /health`
- File: `src/eka/api/schemas.py` — Pydantic models (HealthResponse for now)

### Step 5 — Environment files
- `.env.example` with placeholder values for every config variable
- `.env` added to `.gitignore`

### Step 6 — Tool configuration in pyproject.toml
- `[tool.ruff]` — lint rules (E, F, I, UP, B)
- `[tool.black]` — line length 100
- `[tool.mypy]` — strict mode on src/
- `[tool.pytest.ini_options]` — testpaths, coverage settings

### Step 7 — Pre-commit hooks
- File: `.pre-commit-config.yaml`
- Hooks: ruff (lint + fix), black (format check)
- Run `uv run pre-commit install` to activate

### Step 8 — Test scaffold
- `tests/__init__.py`
- `tests/unit/__init__.py`
- `tests/integration/__init__.py`
- One smoke test: `tests/unit/test_health.py` — imports the FastAPI app and checks /health via TestClient

### Step 9 — README skeleton
- Getting Started section with exact commands
- Project structure overview

## Dependencies (M0 only)
```
fastapi
uvicorn[standard]
pydantic-settings
pytest
pytest-cov
httpx          # needed by FastAPI TestClient
black
ruff
mypy
pre-commit
```

## Key Technical Decisions

**`src/` layout (not flat)**
Using `src/eka/` instead of a top-level `eka/` prevents accidental imports of the un-installed package during testing. It's the modern Python packaging best practice.

**`uv run` prefix**
All commands use `uv run` which automatically activates the virtual environment. No need to manually `activate` the venv.

**Pydantic v2 settings**
`pydantic-settings` in v2 uses `model_config = SettingsConfigDict(...)` instead of the old `class Config`. We use the v2 style throughout — fewer surprises when other pydantic models are added later.
