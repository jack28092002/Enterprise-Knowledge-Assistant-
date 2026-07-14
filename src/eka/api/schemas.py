"""
Pydantic request/response models for the FastAPI API.

Keeping schemas in their own file means route handlers stay lean
and models are independently testable (no FastAPI import needed).
"""

from pydantic import BaseModel, Field

# ── Health ─────────────────────────────────────────────────────────────────────


class HealthResponse(BaseModel):
    """Response model for GET /health."""

    status: str = Field(description="Service status. 'ok' when healthy.")
    version: str = Field(description="Application version string.")
    environment: str = Field(description="Active application environment.")


# ── Query ──────────────────────────────────────────────────────────────────────


class QueryRequest(BaseModel):
    """Request model for POST /query."""

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Natural-language question to ask over the document corpus.",
    )


class SourceReference(BaseModel):
    """
    A single source chunk cited in the answer.

    Carries the chunk text so the consumer can display the evidence,
    plus metadata for traceability back to the original document.
    """

    filename: str = Field(description="Source document filename (e.g. 'policy.pdf').")
    page: int = Field(description="0-indexed page number within the source document.")
    chunk_index: int = Field(description="Position of this chunk within the page.")
    relevance_score: float = Field(
        description="Similarity score in [0, 1]. Higher = more relevant."
    )
    content: str = Field(description="The chunk text used to generate the answer.")


class QueryResponse(BaseModel):
    """
    Response model for POST /query.

    In M3: answer is a placeholder; sources contains the retrieved chunks.
    In M4: answer is replaced with a real LLM-generated answer.
    """

    question: str = Field(description="Original question echoed back.")
    answer: str = Field(description="LLM-generated answer (stub in M3, real in M4).")
    sources: list[SourceReference] = Field(
        description="Retrieved chunks used to generate the answer, sorted by relevance."
    )


# ── Ingest ─────────────────────────────────────────────────────────────────────


class IngestResponse(BaseModel):
    """Response model for POST /ingest."""

    message: str = Field(description="Human-readable status message.")
    documents_processed: int = Field(description="Number of documents ingested.")
    chunks_created: int = Field(description="Total chunks stored in the vector DB.")
