"""
Unit tests for DocumentChunker.

Written BEFORE the implementation (TDD).
All tests import from eka.ingestion.chunker which is currently a stub —
they are expected to FAIL until Task 4 implements the chunker.

Interview talking point:
    "Writing tests first forced me to define the exact interface before
    coding. When the tests went green, I knew the contract was met —
    not just that the code ran without errors."
"""

import pytest

from eka.ingestion.chunker import DocumentChunker
from eka.ingestion.models import DocumentChunk, RawDocument

# ── Fixtures ───────────────────────────────────────────────────────────────────


@pytest.fixture
def chunker() -> DocumentChunker:
    """Standard chunker with small size so tests don't need huge inputs."""
    return DocumentChunker(chunk_size=100, chunk_overlap=20)


@pytest.fixture
def long_doc() -> RawDocument:
    """
    A document long enough to produce multiple chunks at size=100 AND
    trigger within-paragraph splitting (so overlap can be detected).

    We use a single long paragraph with no double-newlines, forcing the
    splitter to cut mid-text where overlap actually applies.
    The content is ~600 chars, well over chunk_size=100.
    """
    # Single continuous paragraph — no \n\n so splitter must cut mid-text
    words = ("the quick brown fox jumps over the lazy dog " * 15).strip()  # ~660 chars
    return RawDocument(
        content=words,
        metadata={"source": "test.pdf", "page": 0},
    )


@pytest.fixture
def short_doc() -> RawDocument:
    """A document shorter than chunk_size — should produce exactly one chunk."""
    return RawDocument(
        content="Short content.",
        metadata={"source": "short.pdf", "page": 1},
    )


# ── Tests ──────────────────────────────────────────────────────────────────────


def test_chunk_size_respected(chunker: DocumentChunker, long_doc: RawDocument) -> None:
    """Every chunk must be at most chunk_size characters long."""
    chunks = chunker.chunk(long_doc)
    assert len(chunks) > 0
    for chunk in chunks:
        assert len(chunk.content) <= chunker.chunk_size, (
            f"Chunk exceeded size limit: {len(chunk.content)} > {chunker.chunk_size}\n"
            f"Content: {chunk.content!r}"
        )


def test_multiple_chunks_produced(chunker: DocumentChunker, long_doc: RawDocument) -> None:
    """A document longer than chunk_size must produce more than one chunk."""
    chunks = chunker.chunk(long_doc)
    assert len(chunks) > 1, "Expected multiple chunks for a long document"


def test_overlap_between_consecutive_chunks(
    chunker: DocumentChunker, long_doc: RawDocument
) -> None:  # noqa: E501
    """
    Consecutive chunks must share some characters (overlap).

    We verify this by checking that the end of chunk[N] appears somewhere
    near the start of chunk[N+1]. We use a 10-char probe from the end of
    chunk N and look for it in the first (chunk_overlap * 2) chars of chunk N+1.
    """
    chunks = chunker.chunk(long_doc)
    assert len(chunks) >= 2, "Need at least 2 chunks to test overlap"

    found_overlap = False
    for i in range(len(chunks) - 1):
        probe = chunks[i].content[-10:].strip()
        search_window = chunks[i + 1].content[: chunker.chunk_overlap * 2]
        if probe and probe in search_window:
            found_overlap = True
            break

    assert found_overlap, (
        "No overlap detected between any consecutive chunk pair. "
        f"chunk_overlap={chunker.chunk_overlap}"
    )


def test_chunk_metadata_contains_source(chunker: DocumentChunker, long_doc: RawDocument) -> None:
    """Every chunk must carry the source filename from the original document."""
    chunks = chunker.chunk(long_doc)
    for chunk in chunks:
        assert "source" in chunk.metadata, f"Missing 'source' in metadata: {chunk.metadata}"
        assert chunk.metadata["source"] == "test.pdf"


def test_chunk_metadata_contains_chunk_index(
    chunker: DocumentChunker, long_doc: RawDocument
) -> None:
    """Every chunk must have a chunk_index that increments from 0."""
    chunks = chunker.chunk(long_doc)
    for i, chunk in enumerate(chunks):
        assert "chunk_index" in chunk.metadata, f"Missing 'chunk_index' in chunk {i}"
        assert chunk.metadata["chunk_index"] == i


def test_chunk_metadata_contains_page(chunker: DocumentChunker, long_doc: RawDocument) -> None:
    """Every chunk must inherit the page number from the source document."""
    chunks = chunker.chunk(long_doc)
    for chunk in chunks:
        assert "page" in chunk.metadata, f"Missing 'page' in metadata: {chunk.metadata}"
        assert chunk.metadata["page"] == 0


def test_empty_document_returns_empty_list(chunker: DocumentChunker) -> None:
    """An empty document must return an empty list, not raise an exception."""
    empty_doc = RawDocument(content="", metadata={"source": "empty.pdf", "page": 0})
    chunks = chunker.chunk(empty_doc)
    assert chunks == [], f"Expected [], got {chunks}"


def test_short_document_produces_one_chunk(
    chunker: DocumentChunker, short_doc: RawDocument
) -> None:
    """A document shorter than chunk_size must produce exactly one chunk."""
    chunks = chunker.chunk(short_doc)
    assert len(chunks) == 1
    assert chunks[0].content == short_doc.content


def test_chunk_many_flattens_multiple_docs(
    chunker: DocumentChunker, long_doc: RawDocument, short_doc: RawDocument
) -> None:
    """chunk_many must return a flat list of chunks from all documents combined."""
    chunks = chunker.chunk_many([long_doc, short_doc])
    assert len(chunks) > 1
    # All returned objects must be DocumentChunk instances
    for chunk in chunks:
        assert isinstance(chunk, DocumentChunk)


def test_chunk_many_empty_input(chunker: DocumentChunker) -> None:
    """chunk_many with an empty list must return an empty list."""
    assert chunker.chunk_many([]) == []


def test_returns_document_chunk_instances(chunker: DocumentChunker, short_doc: RawDocument) -> None:
    """chunk() must return DocumentChunk instances, not raw dicts or strings."""
    chunks = chunker.chunk(short_doc)
    assert all(isinstance(c, DocumentChunk) for c in chunks)
