"""
Document loader: reads PDF and Markdown files from disk into RawDocuments.

Design decisions:
- One RawDocument per PDF page: PDF pages are natural semantic boundaries.
  Chunking across page breaks often produces incoherent chunks. Starting
  each page fresh preserves page numbers for accurate source citations.
- One RawDocument per Markdown file: markdown files tend to be smaller
  and self-contained, so splitting at file level is appropriate.
- Graceful degradation: corrupt PDFs and unsupported file types are
  logged and skipped — they never crash the pipeline.

Supported extensions: .pdf, .md, .markdown
Everything else is silently skipped with a warning log.

Interview talking point:
    "I wrote the loader from scratch with pypdf rather than using
    LangChain's community loaders. This removed a dependency that
    required a C compiler to build on Windows, and gave me full
    control over the error handling logic."
"""

import logging
from pathlib import Path

import pypdf
import pypdf.errors

from eka.ingestion.models import RawDocument

logger = logging.getLogger(__name__)

# File extensions this loader supports
SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown"}


class DocumentLoader:
    """
    Loads PDF and Markdown files from disk into RawDocument objects.

    All public methods return lists (possibly empty) and never raise
    exceptions for bad input — errors are logged and the file is skipped.
    """

    # ── PDF ────────────────────────────────────────────────────────────────────

    def load_pdf(self, path: Path) -> list[RawDocument]:
        """
        Load a PDF file and return one RawDocument per page.

        Pages with no extractable text (e.g. scanned images without OCR)
        are included with empty content — the chunker handles empty docs
        gracefully by returning an empty chunk list.

        Args:
            path: Path to the PDF file.

        Returns:
            List of RawDocument, one per page. Empty list on any error.
        """
        try:
            reader = pypdf.PdfReader(str(path))
        except pypdf.errors.PdfReadError as exc:
            logger.error("Failed to read PDF '%s': %s — skipping", path.name, exc)
            return []
        except Exception as exc:  # noqa: BLE001
            logger.error("Unexpected error reading '%s': %s — skipping", path.name, exc)
            return []

        docs: list[RawDocument] = []
        for page_num, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Could not extract text from page %d of '%s': %s — using empty string",
                    page_num,
                    path.name,
                    exc,
                )
                text = ""

            docs.append(
                RawDocument(
                    content=text,
                    metadata={"source": path.name, "page": page_num},
                )
            )

        logger.debug("Loaded PDF '%s': %d pages", path.name, len(docs))
        return docs

    # ── Markdown ───────────────────────────────────────────────────────────────

    def load_markdown(self, path: Path) -> list[RawDocument]:
        """
        Load a Markdown file and return a single RawDocument.

        The whole file is treated as one document. Markdown syntax is
        preserved in the content — the LLM handles it well, and stripping
        it could remove semantic structure (headings, lists).

        Args:
            path: Path to the .md or .markdown file.

        Returns:
            List with one RawDocument. Empty list on read error.
        """
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.error("Failed to read markdown '%s': %s — skipping", path.name, exc)
            return []

        logger.debug("Loaded markdown '%s': %d chars", path.name, len(content))
        return [
            RawDocument(
                content=content,
                metadata={"source": path.name, "page": 0},
            )
        ]

    # ── Directory ──────────────────────────────────────────────────────────────

    def load_directory(self, directory: Path) -> list[RawDocument]:
        """
        Load all supported documents from a directory (non-recursive).

        Files with unsupported extensions are skipped with a warning.
        Subdirectories are ignored.

        Args:
            directory: Path to the directory containing documents.

        Returns:
            Flat list of RawDocument from all supported files found.
        """
        if not directory.exists():
            logger.error("Data directory '%s' does not exist", directory)
            return []

        all_docs: list[RawDocument] = []
        found_files = sorted(directory.iterdir())  # sorted for deterministic order

        for file_path in found_files:
            if not file_path.is_file():
                continue  # skip subdirectories

            ext = file_path.suffix.lower()

            if ext == ".pdf":
                all_docs.extend(self.load_pdf(file_path))
            elif ext in {".md", ".markdown"}:
                all_docs.extend(self.load_markdown(file_path))
            else:
                logger.warning(
                    "Unsupported file type '%s' — skipping (supported: %s)",
                    file_path.name,
                    ", ".join(sorted(SUPPORTED_EXTENSIONS)),
                )

        logger.info(
            "load_directory '%s': %d files scanned, %d document pages loaded",
            directory,
            sum(1 for f in found_files if f.is_file()),
            len(all_docs),
        )
        return all_docs
