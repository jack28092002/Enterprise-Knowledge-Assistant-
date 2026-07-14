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
    """Always returns HTTP 200 with status 'ok' if the server is up."""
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
        "chunks them, embeds each chunk, and persists to LanceDB. "
        "Safe to call multiple times — upsert ensures no duplicates."
    ),
    tags=["pipeline"],
)
def ingest_documents() -> IngestResponse:
    """
    Run the full ingestion pipeline (load → chunk → embed → store).

    Steps:
        1. Load .pdf and .md files from DATA_RAW_DIR
        2. Chunk each document (CHUNK_SIZE / CHUNK_OVERLAP)
        3. Embed all chunks with the configured embedding model
        4. Upsert chunks + vectors into LanceDB (idempotent)

    Returns:
        IngestResponse with documents_processed and chunks_created counts.

    Raises:
        HTTP 422 if DATA_RAW_DIR does not exist.
        HTTP 500 if the pipeline raises an unexpected exception.

    Interview talking point:
        "The endpoint is idempotent — calling it twice on the same
        documents produces the same result. The upsert uses a deterministic
        id ({source}_{page}_{chunk_index}) so re-ingestion overwrites
        rather than duplicates."
    """
    data_dir = Path(settings.data_raw_dir)

    if not data_dir.exists():
        raise HTTPException(
            status_code=422,
            detail=(
                f"Data directory '{data_dir}' does not exist. "
                "Create it and add documents, or set DATA_RAW_DIR in your .env."
            ),
        )

    try:
        pipeline = build_pipeline(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            vector_db_path=settings.vector_db_path,
            collection_name=settings.vector_db_collection,
            embedding_model=settings.embedding_model,
            persist=True,
        )
        chunks = pipeline.run(data_dir)
    except Exception as exc:
        logger.exception("Ingestion pipeline failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    sources = {str(c.metadata.get("source", "")) for c in chunks}
    documents_processed = len(sources)

    logger.info("Ingest complete: %d documents, %d chunks", documents_processed, len(chunks))

    return IngestResponse(
        message=(
            f"Ingested {documents_processed} document(s) → "
            f"{len(chunks)} chunks embedded and stored in LanceDB."
        ),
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
