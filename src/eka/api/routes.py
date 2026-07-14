"""
API route definitions.

Routes are registered on a router and mounted in main.py.
Keeping routes in their own file makes testing easier — import the
router without starting the full app.

Factory functions (build_pipeline, build_retriever) are defined here
so tests can patch them at the module level without touching the
implementation classes.
"""

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException

from eka.api.schemas import (
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceReference,
)
from eka.config import settings
from eka.embedding.huggingface import HuggingFaceEmbedder
from eka.ingestion.pipeline import build_pipeline
from eka.retrieval.retriever import Retriever
from eka.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Factories ──────────────────────────────────────────────────────────────────


def build_retriever() -> Retriever:
    """
    Build a ready-to-use Retriever from the current settings.

    Extracted as a top-level function so tests can patch it cleanly:
        with patch("eka.api.routes.build_retriever") as mock: ...

    Interview talking point:
        "I put the factory at module level, not inside the route handler,
        so integration tests can replace the whole retriever with a fake
        in one line — no dependency injection framework needed."
    """
    embedder = HuggingFaceEmbedder(model_name=settings.embedding_model)
    store = VectorStore(
        path=settings.vector_db_path,
        collection_name=settings.vector_db_collection,
    )
    return Retriever(embedder=embedder, vector_store=store)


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

    Returns:
        IngestResponse with documents_processed and chunks_created counts.

    Raises:
        HTTP 422 if DATA_RAW_DIR does not exist.
        HTTP 500 if the pipeline raises an unexpected exception.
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


# ── Query ───────────────────────────────────────────────────────────────────────


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question",
    description=(
        "Embeds the question, retrieves the top-K most relevant chunks from "
        "the vector store, and returns them with source citations. "
        "In M3 the answer field is a placeholder — LLM generation is added in M4."
    ),
    tags=["pipeline"],
)
def query_documents(request: QueryRequest) -> QueryResponse:
    """
    Retrieve the most relevant chunks for a natural-language question.

    Steps (M3):
        1. Embed the question with the configured embedding model.
        2. Search LanceDB for the top RETRIEVAL_TOP_K most similar chunks.
        3. Return the chunks as SourceReference objects with the question echoed.

    The answer field is a stub in M3 — it will be replaced with a real
    LLM-generated answer in M4 once the generation layer is added.

    Args:
        request: QueryRequest containing the user's question.

    Returns:
        QueryResponse with question, stub answer, and retrieved sources.

    Raises:
        HTTP 422 if question is empty or exceeds 2000 characters
              (enforced by Pydantic on the QueryRequest model).
        HTTP 500 if retrieval raises an unexpected exception.

    Interview talking point:
        "I return an empty sources list with a clear message when the vector
        store has no matching chunks, rather than a 503. This lets the client
        always inspect the response body and display a human-readable hint —
        much friendlier for the demo user persona."
    """
    try:
        retriever = build_retriever()
        retrieved = retriever.search(
            query=request.question,
            top_k=settings.retrieval_top_k,
        )
    except Exception as exc:
        logger.exception("Retrieval failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {exc}") from exc

    if not retrieved:
        logger.info("Query: %r → no matching chunks found in vector store", request.question)
        return QueryResponse(
            question=request.question,
            answer=(
                "No relevant documents were found. "
                "Please call POST /ingest first to load your documents, "
                "then try your question again."
            ),
            sources=[],
        )

    sources = [
        SourceReference(
            filename=chunk.source,
            page=chunk.page,
            chunk_index=chunk.chunk_index,
            relevance_score=chunk.score,
            content=chunk.content,
        )
        for chunk in retrieved
    ]

    logger.info(
        "Query: %r → %d sources (top=%.3f)",
        request.question,
        len(sources),
        sources[0].relevance_score if sources else 0.0,
    )

    return QueryResponse(
        question=request.question,
        answer=(
            f"Retrieved {len(sources)} relevant chunk(s). " "LLM answer generation is coming in M4."
        ),
        sources=sources,
    )
