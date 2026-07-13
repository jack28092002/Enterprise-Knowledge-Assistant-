"""
API route definitions.

Routes are registered on a router and mounted in main.py.
Keeping routes separate from the app instance makes testing easier —
you can import the router without starting the full app.
"""

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException

from eka.api.schemas import HealthResponse, IngestResponse, QueryRequest, QueryResponse
from eka.config import settings
from eka.ingestion.pipeline import build_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Health ─────────────────────────────────────────────────────────────────────


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns service status. Use this to verify the server is running.",
    tags=["ops"],
)
def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Always returns HTTP 200 with status 'ok' if the server is up.
    In later milestones this will also check vector DB connectivity.
    """
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        environment=settings.app_env.value,
    )


# ── Ingest ─────────────────────────────────────────────────────────────────────


@router.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingest documents",
    description=(
        "Loads all PDF and Markdown files from the configured data directory, "
        "splits them into chunks, and returns the counts. "
        "In M2 the chunks will also be embedded and stored in ChromaDB."
    ),
    tags=["pipeline"],
)
def ingest_documents() -> IngestResponse:
    """
    Run the ingestion pipeline over the configured data directory.

    Steps (M1):
        1. Load .pdf and .md files from DATA_RAW_DIR
        2. Chunk each document with the configured chunk_size / chunk_overlap
        3. Return counts (embedding + vector store write comes in M2)

    Returns:
        IngestResponse with documents_processed and chunks_created counts.

    Raises:
        HTTP 500 if the pipeline raises an unexpected exception.

    Interview talking point:
        "The /ingest endpoint is idempotent in intent — you can call it
        multiple times. In M2, re-ingesting clears the collection first
        to avoid duplicate embeddings."
    """
    data_dir = Path(settings.data_raw_dir)

    if not data_dir.exists():
        raise HTTPException(
            status_code=422,
            detail=f"Data directory '{data_dir}' does not exist. "
            "Create it and add documents, or set DATA_RAW_DIR in your .env.",
        )

    try:
        pipeline = build_pipeline(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        chunks = pipeline.run(data_dir)
    except Exception as exc:
        logger.exception("Ingestion pipeline failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    # Count unique source documents (not pages)
    sources = {str(c.metadata.get("source", "")) for c in chunks}
    documents_processed = len(sources)

    logger.info(
        "Ingest complete: %d documents, %d chunks",
        documents_processed,
        len(chunks),
    )

    return IngestResponse(
        message=f"Ingested {documents_processed} document(s) into {len(chunks)} chunks. "
        "Embedding and vector store write coming in M2.",
        documents_processed=documents_processed,
        chunks_created=len(chunks),
    )


# ── Query (stub) ───────────────────────────────────────────────────────────────


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question",
    description=(
        "Accepts a natural-language question and returns a grounded answer "
        "with source citations. Implemented in M4."
    ),
    tags=["pipeline"],
)
def query_documents(request: QueryRequest) -> QueryResponse:
    """Stub endpoint — full implementation in Milestone M4."""
    return QueryResponse(
        answer="Query pipeline not yet implemented. Coming in M4.",
        sources=[],
        question=request.question,
    )
