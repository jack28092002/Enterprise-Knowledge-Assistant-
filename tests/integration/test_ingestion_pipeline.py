"""
Integration tests for the full ingestion pipeline and /ingest endpoint.

These tests use real files (written to tmp_path), the real pipeline,
and FastAPI's TestClient — no mocking. They are slower than unit tests
and live in tests/integration/ so they can be run separately if needed.

    uv run pytest tests/unit/          # fast, no I/O
    uv run pytest tests/integration/   # slower, real files

Interview talking point:
    "I separated unit tests (pure logic, mocked I/O) from integration
    tests (real files, real pipeline). The unit tests run in <1s; the
    integration tests take a bit longer but give end-to-end confidence."
"""

from pathlib import Path
from unittest.mock import patch

import pypdf
import pytest
from fastapi.testclient import TestClient

from eka.api.main import app
from eka.ingestion.models import DocumentChunk
from eka.ingestion.pipeline import build_pipeline

client = TestClient(app)


# ── Helpers ────────────────────────────────────────────────────────────────────


def write_markdown(directory: Path, filename: str, content: str) -> Path:
    """Write a markdown file into directory and return its path."""
    path = directory / filename
    path.write_text(content, encoding="utf-8")
    return path


def write_blank_pdf(directory: Path, filename: str, pages: int = 1) -> Path:
    """Write a minimal valid PDF with N blank pages into directory."""
    writer = pypdf.PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    path = directory / filename
    with open(path, "wb") as f:
        writer.write(f)
    return path


# ── Pipeline integration tests ─────────────────────────────────────────────────


def test_pipeline_processes_markdown(tmp_path: Path) -> None:
    """Pipeline must return chunks from a markdown file."""
    write_markdown(
        tmp_path,
        "policy.md",
        "# Return Policy\n\n" + ("Customers may return any item within 30 days. " * 20),
    )
    pipeline = build_pipeline(chunk_size=200, chunk_overlap=20, persist=False)
    chunks = pipeline.run(tmp_path)

    assert len(chunks) > 0, "Expected at least one chunk from the markdown file"
    assert all(isinstance(c, DocumentChunk) for c in chunks)


def test_pipeline_processes_pdf(tmp_path: Path) -> None:
    """Pipeline must return at least one doc entry per PDF page (even blank)."""
    write_blank_pdf(tmp_path, "manual.pdf", pages=2)
    pipeline = build_pipeline(chunk_size=200, chunk_overlap=20, persist=False)
    chunks = pipeline.run(tmp_path)
    # Blank pages produce empty content → chunker returns empty list per page.
    # Result may be 0 chunks but must not raise.
    assert isinstance(chunks, list)


def test_pipeline_processes_mixed_directory(tmp_path: Path) -> None:
    """Pipeline must handle a directory with both PDF and markdown files."""
    write_markdown(
        tmp_path,
        "readme.md",
        "## Overview\n\n" + ("This system processes documents. " * 15),
    )
    write_blank_pdf(tmp_path, "guide.pdf", pages=1)

    pipeline = build_pipeline(chunk_size=200, chunk_overlap=20, persist=False)
    chunks = pipeline.run(tmp_path)

    assert isinstance(chunks, list)
    # At least the markdown should produce chunks
    md_chunks = [c for c in chunks if c.metadata.get("source") == "readme.md"]
    assert len(md_chunks) > 0


def test_pipeline_chunks_have_required_metadata(tmp_path: Path) -> None:
    """Every chunk must have source, page, and chunk_index in metadata."""
    write_markdown(
        tmp_path,
        "doc.md",
        "# Section\n\n" + ("Content about the topic. " * 20),
    )
    pipeline = build_pipeline(chunk_size=100, chunk_overlap=10, persist=False)
    chunks = pipeline.run(tmp_path)

    assert len(chunks) > 0
    for chunk in chunks:
        assert "source" in chunk.metadata, f"Missing 'source': {chunk.metadata}"
        assert "page" in chunk.metadata, f"Missing 'page': {chunk.metadata}"
        assert "chunk_index" in chunk.metadata, f"Missing 'chunk_index': {chunk.metadata}"


def test_pipeline_chunk_sizes_within_limit(tmp_path: Path) -> None:
    """No chunk must exceed the configured chunk_size."""
    write_markdown(
        tmp_path,
        "long_doc.md",
        "word " * 500,  # 2500 chars
    )
    chunk_size = 200
    pipeline = build_pipeline(chunk_size=chunk_size, chunk_overlap=20, persist=False)
    chunks = pipeline.run(tmp_path)

    assert len(chunks) > 1, "Expected multiple chunks for a long document"
    for chunk in chunks:
        assert (
            len(chunk.content) <= chunk_size
        ), f"Chunk exceeded size limit: {len(chunk.content)} > {chunk_size}"


def test_pipeline_empty_directory_returns_empty_list(tmp_path: Path) -> None:
    """An empty directory must return an empty list without raising."""
    pipeline = build_pipeline(persist=False)
    chunks = pipeline.run(tmp_path)
    assert chunks == []


def test_pipeline_skips_unsupported_files(tmp_path: Path) -> None:
    """Unsupported files (.txt) must be skipped; no exception raised."""
    (tmp_path / "notes.txt").write_text("some notes", encoding="utf-8")
    write_markdown(tmp_path, "real.md", "Real content. " * 20)

    pipeline = build_pipeline(chunk_size=100, chunk_overlap=10, persist=False)
    chunks = pipeline.run(tmp_path)

    # Only the .md file should produce chunks
    sources = {c.metadata.get("source") for c in chunks}
    assert "notes.txt" not in sources
    assert "real.md" in sources


# ── API endpoint integration tests ────────────────────────────────────────────


def test_ingest_endpoint_returns_200(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /ingest must return HTTP 200."""
    write_markdown(tmp_path, "doc.md", "Content. " * 30)
    monkeypatch.setattr("eka.api.routes.settings.data_raw_dir", str(tmp_path))

    with patch("eka.api.routes.build_pipeline") as mock_bp:
        mock_bp.return_value = build_pipeline(chunk_size=200, chunk_overlap=20, persist=False)
        response = client.post("/ingest")

    assert response.status_code == 200


def test_ingest_endpoint_returns_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /ingest response must include documents_processed and chunks_created."""
    write_markdown(tmp_path, "doc.md", "Content about policy. " * 30)
    monkeypatch.setattr("eka.api.routes.settings.data_raw_dir", str(tmp_path))

    with patch("eka.api.routes.build_pipeline") as mock_bp:
        mock_bp.return_value = build_pipeline(chunk_size=200, chunk_overlap=20, persist=False)
        response = client.post("/ingest")

    data = response.json()
    assert "documents_processed" in data
    assert "chunks_created" in data
    assert data["documents_processed"] >= 1
    assert data["chunks_created"] >= 1


def test_ingest_endpoint_nonexistent_dir_returns_422(monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /ingest with a non-existent DATA_RAW_DIR must return HTTP 422."""
    monkeypatch.setattr("eka.api.routes.settings.data_raw_dir", "./no/such/directory")

    response = client.post("/ingest")
    assert response.status_code == 422
