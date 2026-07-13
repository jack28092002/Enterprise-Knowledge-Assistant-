"""
Document chunker: splits RawDocuments into DocumentChunks.

Uses LangChain's RecursiveCharacterTextSplitter which tries to split
on natural boundaries in this priority order:
    paragraph breaks (\n\n) → line breaks (\n) → sentence end (. ) → space → character

This produces more semantically coherent chunks than naive fixed-size
character splitting.

Why character-based (not token-based) chunk_size?
    Token counts depend on the tokenizer used by each model — they change
    when you swap embedding models. Character counts are deterministic and
    model-agnostic. At ~4 chars/token average, chunk_size=512 chars ≈ 128
    tokens, well within all-MiniLM-L6-v2's 256-token optimal range.
    See ADR-003 for full justification.

Interview talking point:
    "I chose RecursiveCharacterTextSplitter over a simple split() because
    it respects paragraph and sentence structure. A naive split at exactly
    512 chars could land mid-sentence, losing semantic coherence. The
    recursive approach tries natural boundaries first."
"""

import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from eka.ingestion.models import DocumentChunk, RawDocument

logger = logging.getLogger(__name__)


class DocumentChunker:
    """
    Splits RawDocuments into DocumentChunks using recursive character splitting.

    Args:
        chunk_size:    Maximum characters per chunk. Default 512.
        chunk_overlap: Characters shared between consecutive chunks. Default 50.
                       Overlap prevents meaning loss at chunk boundaries —
                       a sentence split across two chunks remains coherent.
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            # Try these separators in order — fall through to the next if
            # the chunk is still too large after splitting on the current one
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,  # character-based length, not token-based
        )

    def chunk(self, doc: RawDocument) -> list[DocumentChunk]:
        """
        Split a single RawDocument into a list of DocumentChunks.

        Returns an empty list for empty or whitespace-only documents.
        Each chunk inherits the source document's metadata and gets a
        zero-indexed chunk_index added.

        Args:
            doc: The raw document to split.

        Returns:
            List of DocumentChunk objects, possibly empty.
        """
        if not doc.content or not doc.content.strip():
            return []

        raw_chunks: list[str] = self._splitter.split_text(doc.content)

        chunks: list[DocumentChunk] = []
        for i, text in enumerate(raw_chunks):
            if not text.strip():
                continue  # skip chunks that are pure whitespace after splitting
            chunks.append(
                DocumentChunk(
                    content=text,
                    metadata={
                        **doc.metadata,  # inherit source, page, etc.
                        "chunk_index": i,
                    },
                )
            )

        logger.debug(
            "Chunked '%s' page %s → %d chunks",
            doc.metadata.get("source", "unknown"),
            doc.metadata.get("page", "?"),
            len(chunks),
        )
        return chunks

    def chunk_many(self, docs: list[RawDocument]) -> list[DocumentChunk]:
        """
        Split a list of RawDocuments into a flat list of DocumentChunks.

        Processes each document in order and concatenates the results.
        chunk_index resets to 0 for each document (it is per-document,
        not global) so it matches the page-level chunk, useful for citation.

        Args:
            docs: List of raw documents to split.

        Returns:
            Flat list of all DocumentChunk objects from all documents.
        """
        if not docs:
            return []

        all_chunks: list[DocumentChunk] = []
        for doc in docs:
            all_chunks.extend(self.chunk(doc))

        logger.info("chunk_many: %d docs → %d total chunks", len(docs), len(all_chunks))
        return all_chunks
