"""
FastAPI application entry point.

This module creates the app instance and wires up routers, middleware,
and startup/shutdown events. It is the only place that knows about the
full app — individual routers don't import each other.

Run locally with:
    uv run uvicorn eka.api.main:app --reload
"""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from eka.api.routes import router
from eka.config import settings

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=settings.log_level.value,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── Lifespan (replaces deprecated on_event) ────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Manage application startup and shutdown in a single context manager.
    This is the modern FastAPI pattern (replaces the deprecated @app.on_event).

    Everything before `yield` runs on startup.
    Everything after `yield` runs on shutdown.
    """
    # ── Startup ────────────────────────────────────────────────────────────────
    logger.info(
        "Starting %s v%s [%s]",
        settings.app_name,
        settings.app_version,
        settings.app_env.value,
    )
    # In later milestones: initialise vector DB connection, warm up embedding model.

    yield  # server is running — handle requests

    # ── Shutdown ───────────────────────────────────────────────────────────────
    logger.info("Shutting down %s", settings.app_name)


# ── App instance ───────────────────────────────────────────────────────────────
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "A RAG pipeline that lets users ask natural-language questions "
        "over private documents and receive grounded, cited answers."
    ),
    lifespan=lifespan,
    docs_url="/docs",  # Swagger UI at http://localhost:8000/docs
    redoc_url="/redoc",  # ReDoc UI at http://localhost:8000/redoc
)


# ── Router registration ────────────────────────────────────────────────────────
app.include_router(router)


# ── Dev entrypoint ─────────────────────────────────────────────────────────────
def run() -> None:
    """Entry point for the `eka-serve` script defined in pyproject.toml."""
    import uvicorn

    uvicorn.run(
        "eka.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
