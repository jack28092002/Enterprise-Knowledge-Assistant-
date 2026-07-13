"""
Unit tests for DocumentLoader.

Written BEFORE the implementation (TDD).
Tests use tmp_path (pytest's built-in temp directory fixture) to avoid
touching the real filesystem.

Interview talking point:
    "I used pytest's tmp_path fixture so tests are hermetic — they create
    and clean up their own files, and can run in parallel without conflicts."
"""

import io
from pathlib import Path

import pypdf
import pypdf.generic
import pytest

from eka.ingestion.loader import DocumentLoader
from eka.ingestion.models import RawDocument

# ── Helpers ────────────────────────────────────────────────────────────────────


def make_minimal_pdf(text: str) -> bytes:
    """
    Create a minimal but valid single-page PDF containing the given text.
    Uses pypdf's writer so we don't need reportlab or any extra dependency.
    """
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


# ── Fixtures ───────────────────────────────────────────────────────────────────


@pytest.fixture
def loader() -> DocumentLoader:
    return DocumentLoader()


@pytest.fixture
def sample_markdown(tmp_path: Path) -> Path:
    """Write a sample markdown file and return its path."""
    md_file = tmp_path / "sample.md"
    md_file.write_text(
        "# Title\n\nThis is a paragraph.\n\nAnother paragraph here.",
        encoding="utf-8",
    )
    return md_file


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    """Write a minimal valid PDF and return its path."""
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=612, height=792)
    pdf_path = tmp_path / "sample.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)
    return pdf_path


@pytest.fixture
def corrupt_pdf(tmp_path: Path) -> Path:
    """Write a file with .pdf extension but invalid PDF bytes."""
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"this is not a pdf file at all %%EOF")
    return bad_pdf


# ── Markdown tests ─────────────────────────────────────────────────────────────


def test_load_markdown_returns_list(loader: DocumentLoader, sample_markdown: Path) -> None:
    """load_markdown must return a non-empty list."""
    docs = loader.load_markdown(sample_markdown)
    assert isinstance(docs, list)
    assert len(docs) >= 1


def test_load_markdown_content(loader: DocumentLoader, sample_markdown: Path) -> None:
    """The loaded markdown content must contain the file text."""
    docs = loader.load_markdown(sample_markdown)
    combined = " ".join(d.content for d in docs)
    assert "Title" in combined
    assert "paragraph" in combined


def test_load_markdown_metadata_source(loader: DocumentLoader, sample_markdown: Path) -> None:
    """Each RawDocument from a markdown file must have source = filename."""
    docs = loader.load_markdown(sample_markdown)
    for doc in docs:
        assert doc.metadata.get("source") == sample_markdown.name


def test_load_markdown_returns_raw_documents(loader: DocumentLoader, sample_markdown: Path) -> None:
    """load_markdown must return RawDocument instances."""
    docs = loader.load_markdown(sample_markdown)
    assert all(isinstance(d, RawDocument) for d in docs)


# ── PDF tests ──────────────────────────────────────────────────────────────────


def test_load_pdf_returns_list(loader: DocumentLoader, sample_pdf: Path) -> None:
    """load_pdf must return a list (possibly empty for blank pages)."""
    docs = loader.load_pdf(sample_pdf)
    assert isinstance(docs, list)


def test_load_pdf_metadata_source(loader: DocumentLoader, sample_pdf: Path) -> None:
    """Each page doc must have source = filename."""
    docs = loader.load_pdf(sample_pdf)
    for doc in docs:
        assert doc.metadata.get("source") == sample_pdf.name


def test_load_pdf_metadata_page(loader: DocumentLoader, sample_pdf: Path) -> None:
    """Each page doc must have a 'page' key with 0-indexed page number."""
    docs = loader.load_pdf(sample_pdf)
    for i, doc in enumerate(docs):
        assert "page" in doc.metadata
        assert doc.metadata["page"] == i


def test_load_pdf_returns_raw_documents(loader: DocumentLoader, sample_pdf: Path) -> None:
    """load_pdf must return RawDocument instances."""
    docs = loader.load_pdf(sample_pdf)
    assert all(isinstance(d, RawDocument) for d in docs)


def test_corrupt_pdf_does_not_raise(loader: DocumentLoader, corrupt_pdf: Path) -> None:
    """A corrupt PDF must return an empty list, not raise an exception."""
    docs = loader.load_pdf(corrupt_pdf)
    assert docs == []


# ── Directory loading tests ────────────────────────────────────────────────────


def test_load_directory_loads_markdown(  # noqa: E501
    loader: DocumentLoader, tmp_path: Path, sample_markdown: Path
) -> None:
    """load_directory must pick up .md files."""
    docs = loader.load_directory(tmp_path)
    assert any(d.metadata.get("source") == sample_markdown.name for d in docs)


def test_load_directory_skips_unsupported_extensions(
    loader: DocumentLoader, tmp_path: Path
) -> None:
    """load_directory must silently skip .txt and other unsupported files."""
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("some notes", encoding="utf-8")
    # Should not raise, and should not include the txt file content
    docs = loader.load_directory(tmp_path)
    assert all(d.metadata.get("source") != "notes.txt" for d in docs)


def test_load_directory_empty_dir_returns_empty_list(
    loader: DocumentLoader, tmp_path: Path
) -> None:
    """An empty directory must return an empty list."""
    docs = loader.load_directory(tmp_path)
    assert docs == []
