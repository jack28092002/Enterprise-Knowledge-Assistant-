"""
Pydantic request/response models for the FastAPI API.

Keeping schemas in their own file means the route handlers stay lean
and the models are independently testable (no FastAPI import needed).
"""

from pydantic import BaseModel, Field

# ── Health ─────────────────────────────────────────────────────────────────────


class HealthResponse(BaseModel):
    """Response model for GET /health."""

    status: str = Field(description="Service status. 'ok' when healthy.")
    version: str = Field(description="Application version string.")
    environment: str = Field(description="Active application environment.")


# ── Query (stub — fully implemented in M4) ─────────────────────────────────────


class QueryRequest(BaseModel):
    """Request model for POST /query."""

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Natural-language question to ask over the document corpus.",
    )


class SourceReference(BaseModel):
    """A single source document reference cited in an answer."""

    filename: str = Field(description="Source document filename.")
    chunk_index: int = Field(description="Index of the chunk within the document.")
    relevance_score: float = Field(description="Cosine similarity score (0–1).")


class QueryResponse(BaseModel):
    """Response model for POST /query."""

    answer: str = Field(description="LLM-generated answer grounded in retrieved context.")
    sources: list[SourceReference] = Field(description="Source chunks used to generate the answer.")
    question: str = Field(description="Original question echoed back.")


# ── Ingest (stub — fully implemented in M1/M2) ─────────────────────────────────


class IngestResponse(BaseModel):
    """Response model for POST /ingest."""

    message: str = Field(description="Human-readable status message.")
    documents_processed: int = Field(description="Number of documents ingested.")
    chunks_created: int = Field(description="Total chunks stored in the vector DB.")
