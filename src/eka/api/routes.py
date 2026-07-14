"""
API route definitions.

Routes are registered on a router and mounted in main.py.
Keeping routes in their own file makes testing easier — import the
router without starting the full app.

Factory functions (build_pipeline, build_retriever, build_generator) are
defined at module level so tests can patch them without touching the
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
from eka.generation.generator import AnswerGenerator
from eka.generation.ollama import LLMError, OllamaProvider
from eka.ingestion.pipeline import build_pipeline
from eka.retrieval.retriever import Retriever
from eka.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Factories ──────────────────────────────────────────────────────────────────


def build_retriever() -> Retriever:
    """
    Build a ready-to-use Retriever from the current settings.

    Module-level so tests can patch with:
        with patch("eka.api.routes.build_retriever") as mock: ...
    """
    embedder = HuggingFaceEmbedder(model_name=settings.embedding_model)
    store = VectorStore(
        path=settings.vector_db_path,
        collection_name=settings.vector_db_collection,
    )
    return Retriever(embedder=embedder, vector_store=store)


def build_generator() -> AnswerGenerator:
    """
    Build a ready-to-use AnswerGenerator from the current settings.

    Module-level so tests can patch with:
        with patch("eka.api.routes.build_generator") as mock: ...

    Interview talking point:
        "Both factories are at module level — not inside the route handler.
        This means any test can swap the real implementation for a fake in
        one line, with no dependency injection framework needed."
    """
    llm = OllamaProvider(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        timeout=settings.llm_timeout,
    )
    return AnswerGenerator(llm=llm)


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
        "Embeds the question, retrieves the top-K most relevant chunks, "
        "generates a grounded answer via Ollama (or Bedrock in M6), "
        "and returns the answer with source citations."
    ),
    tags=["pipeline"],
)
def query_documents(request: QueryRequest) -> QueryResponse:
    """
    Full RAG pipeline: retrieve → generate → cite.

    Steps:
        1. Embed the question and retrieve top-K chunks from LanceDB (M3).
        2. If no chunks found, return a helpful 'no results' message.
        3. Build a grounded prompt with numbered citation blocks (M4).
        4. Call the LLM (Ollama) and receive the generated answer (M4).
        5. Return the answer with SourceReference objects for each chunk.

    Raises:
        HTTP 422 if question is empty or > 2000 chars (Pydantic validation).
        HTTP 500 if retrieval or generation raises an unexpected exception.

    Interview talking point:
        "The route handler has no RAG logic — it just calls the retriever
        and the generator and assembles the response. If the answer quality
        is bad, I look at the prompt template. If retrieval is off, I tune
        the embedding model or chunk size. Each layer is independently
        debuggable."
    """
    # ── Step 1: Retrieve ───────────────────────────────────────────────────────
    try:
        retriever = build_retriever()
        retrieved = retriever.search(
            query=request.question,
            top_k=settings.retrieval_top_k,
        )
    except Exception as exc:
        logger.exception("Retrieval failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {exc}") from exc

    # ── Step 2: No results ─────────────────────────────────────────────────────
    if not retrieved:
        logger.info("Query: %r → no matching chunks in vector store", request.question)
        return QueryResponse(
            question=request.question,
            answer=(
                "No relevant documents were found. "
                "Please call POST /ingest first to load your documents, "
                "then try your question again."
            ),
            sources=[],
        )

    # ── Step 3+4: Generate ─────────────────────────────────────────────────────
    try:
        generator = build_generator()
        result = generator.generate(
            question=request.question,
            chunks=retrieved,
        )
    except LLMError as exc:
        logger.error("LLM generation failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=(f"LLM generation failed: {exc}. " "Is Ollama running? Try: ollama serve"),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected generation error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc

    # ── Step 5: Assemble response ──────────────────────────────────────────────
    sources = [
        SourceReference(
            filename=chunk.source,
            page=chunk.page,
            chunk_index=chunk.chunk_index,
            relevance_score=chunk.score,
            content=chunk.content,
        )
        for chunk in result.sources
    ]

    logger.info(
        "Query complete: %r → %d sources, answer=%d chars",
        request.question,
        len(sources),
        len(result.answer),
    )

    return QueryResponse(
        question=request.question,
        answer=result.answer,
        sources=sources,
    )
