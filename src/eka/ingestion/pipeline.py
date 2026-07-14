"""
Ingestion pipeline: orchestrates load → chunk → embed → store.

Each step is handled by an independent, swappable component:
    - DocumentLoader:     reads files from disk
    - DocumentChunker:    splits text into overlapping chunks
    - EmbeddingProvider:  converts chunk text to float vectors
    - VectorStore:        persists (text, vector, metadata) to LanceDB

The pipeline itself adds no domain logic — it only wires the components
together and logs progress at each step.

Interview talking point:
    "The pipeline is a thin orchestrator. I can unit-test each component
    in isolation, then integration-test the pipeline end-to-end. Adding
    a new step (e.g., a re-ranking layer) only requires modifying this
    file — not the loader, chunker, embedder, or store."
"""

import logging
from pathlib import Path

from eka.embedding.base import EmbeddingProvider
from eka.embedding.huggingface import HuggingFaceEmbedder
from eka.ingestion.chunker import DocumentChunker
from eka.ingestion.loader import DocumentLoader
from eka.ingestion.models import DocumentChunk
from eka.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """
    Runs the full ingestion flow: load → chunk → embed → store.

    Args:
        loader:       Reads supported file types from disk.
        chunker:      Splits documents into overlapping text chunks.
        embedder:     Converts chunk texts to float vectors.
        vector_store: Persists (text, vector, metadata) to LanceDB.
                      Pass None to skip embedding and storage (chunk-only mode,
                      used by legacy tests and when persist=False).
    """

    def __init__(
        self,
        loader: DocumentLoader,
        chunker: DocumentChunker,
        embedder: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.loader = loader
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store

    def run(self, data_dir: Path) -> list[DocumentChunk]:
        """
        Ingest all documents from data_dir through the full pipeline.

        Steps:
            1. Load all .pdf and .md files from data_dir
            2. Chunk each document (configurable size / overlap)
            3. Embed all chunks in one batch (if embedder is set)
            4. Upsert (text, vector, metadata) into LanceDB (if store is set)

        Args:
            data_dir: Directory containing raw documents.

        Returns:
            Flat list of DocumentChunk objects (same whether or not
            embedding/storage is performed — callers get chunks back
            for inspection and testing).
        """
        logger.info("Ingestion pipeline starting. Source: '%s'", data_dir)

        # ── Step 1: Load ───────────────────────────────────────────────────────
        raw_docs = self.loader.load_directory(data_dir)
        if not raw_docs:
            logger.warning("No documents loaded from '%s'", data_dir)
            return []
        logger.info("Loaded %d raw document pages", len(raw_docs))

        # ── Step 2: Chunk ──────────────────────────────────────────────────────
        chunks = self.chunker.chunk_many(raw_docs)
        if not chunks:
            logger.warning("Chunking produced 0 chunks from %d pages", len(raw_docs))
            return []
        logger.info("Chunked %d pages → %d chunks", len(raw_docs), len(chunks))

        # ── Step 3: Embed ──────────────────────────────────────────────────────
        if self.embedder is None or self.vector_store is None:
            logger.info("No embedder/store configured — skipping embed+store steps")
            return chunks

        texts = [c.content for c in chunks]
        logger.info("Embedding %d chunks...", len(texts))
        embeddings = self.embedder.embed(texts)
        logger.info("Embedding complete.")

        # ── Step 4: Store ──────────────────────────────────────────────────────
        self.vector_store.upsert(chunks, embeddings)
        logger.info(
            "Pipeline complete: %d pages → %d chunks → stored in vector DB",
            len(raw_docs),
            len(chunks),
        )

        return chunks


def build_pipeline(
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    vector_db_path: str = "./data/vectordb",
    collection_name: str = "eka_documents",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    persist: bool = True,
) -> IngestionPipeline:
    """
    Factory: build a ready-to-use IngestionPipeline.

    Args:
        chunk_size:       Max characters per chunk.
        chunk_overlap:    Overlap between consecutive chunks.
        vector_db_path:   Directory for LanceDB persistence.
        collection_name:  LanceDB table name.
        embedding_model:  HuggingFace model identifier.
        persist:          If False, skip embedding and vector store.
                          Useful in tests that only need chunking.

    Returns:
        Configured IngestionPipeline.
    """
    loader = DocumentLoader()
    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    if not persist:
        return IngestionPipeline(loader=loader, chunker=chunker)

    embedder = HuggingFaceEmbedder(model_name=embedding_model)
    store = VectorStore(path=vector_db_path, collection_name=collection_name)
    return IngestionPipeline(loader=loader, chunker=chunker, embedder=embedder, vector_store=store)
