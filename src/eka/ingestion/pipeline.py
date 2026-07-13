"""
Ingestion pipeline: orchestrates load → chunk.

This is deliberately thin — it wires together the DocumentLoader and
DocumentChunker without adding logic of its own. Each component is
independently testable; the pipeline just connects them.

In M2 this pipeline will gain a third step: embed → store.
The signature of `run()` will not change — callers won't need updating.

Interview talking point:
    "The pipeline follows the single-responsibility principle. Each class
    does one thing: the loader reads files, the chunker splits text, the
    pipeline orchestrates. This made it easy to test each piece in
    isolation and swap implementations without touching other layers."
"""

import logging
from pathlib import Path

from eka.ingestion.chunker import DocumentChunker
from eka.ingestion.loader import DocumentLoader
from eka.ingestion.models import DocumentChunk

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """
    Runs the full M1 ingestion flow: load documents → chunk into pieces.

    In M2, a third step (embed → store) will be added here.

    Args:
        loader:  DocumentLoader instance.
        chunker: DocumentChunker instance.
    """

    def __init__(self, loader: DocumentLoader, chunker: DocumentChunker) -> None:
        self.loader = loader
        self.chunker = chunker

    def run(self, data_dir: Path) -> list[DocumentChunk]:
        """
        Ingest all documents from data_dir and return their chunks.

        Steps:
            1. Load all .pdf and .md files from data_dir
            2. Chunk each document using the configured chunker
            3. Return the flat list of chunks (ready for embedding in M2)

        Args:
            data_dir: Directory containing raw documents.

        Returns:
            Flat list of DocumentChunk objects.
            Empty list if data_dir is empty or no supported files found.
        """
        logger.info("Ingestion pipeline starting. Source: '%s'", data_dir)

        # Step 1: Load
        raw_docs = self.loader.load_directory(data_dir)
        if not raw_docs:
            logger.warning("No documents loaded from '%s'", data_dir)
            return []

        logger.info("Loaded %d raw document pages", len(raw_docs))

        # Step 2: Chunk
        chunks = self.chunker.chunk_many(raw_docs)

        logger.info(
            "Ingestion complete: %d pages → %d chunks",
            len(raw_docs),
            len(chunks),
        )
        return chunks


def build_pipeline(chunk_size: int = 512, chunk_overlap: int = 50) -> IngestionPipeline:
    """
    Factory function: build a ready-to-use IngestionPipeline with defaults.

    Using a factory keeps the API route clean — it doesn't need to know
    how to construct a loader or chunker, just call build_pipeline().

    Args:
        chunk_size:    Max characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        Configured IngestionPipeline instance.
    """
    loader = DocumentLoader()
    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return IngestionPipeline(loader=loader, chunker=chunker)
