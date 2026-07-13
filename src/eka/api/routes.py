"""
API route definitions.

Routes are registered on a router and mounted in main.py.
Keeping routes separate from the app instance makes testing easier —
you can import the router without starting the full app.
"""

from fastapi import APIRouter

from eka.api.schemas import HealthResponse, IngestResponse, QueryRequest, QueryResponse
from eka.config import settings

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


# ── Ingest (stub) ──────────────────────────────────────────────────────────────


@router.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingest documents",
    description="Triggers document ingestion from the configured data directory. Implemented in M1/M2.",  # noqa: E501
    tags=["pipeline"],
)
def ingest_documents() -> IngestResponse:
    """Stub endpoint — full implementation in Milestone M1/M2."""
    return IngestResponse(
        message="Ingestion pipeline not yet implemented. Coming in M1/M2.",
        documents_processed=0,
        chunks_created=0,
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
