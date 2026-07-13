"""
Data models for the ingestion pipeline.

Deliberately plain dataclasses — no Pydantic, no LangChain dependency.
This keeps them importable anywhere in the codebase without pulling in
heavy dependencies, and makes them trivial to test.

Interview talking point:
    "I separated the data models from the processing logic so that the
    embedder, retriever, and evaluator can all import DocumentChunk
    without depending on the ingestion pipeline."
"""

from dataclasses import dataclass, field


@dataclass
class RawDocument:
    """
    The raw output of a document loader.

    One RawDocument is produced per PDF page (so page numbers are preserved)
    or per markdown file (whole file = one document).

    Attributes:
        content:  The extracted plain text of this page / file.
        metadata: At minimum {"source": "filename.pdf", "page": 0}.
                  Page is 0-indexed for PDFs; always 0 for markdown files.
    """

    content: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class DocumentChunk:
    """
    A single chunk ready to be embedded and stored in the vector DB.

    Produced by DocumentChunker from a RawDocument.

    Attributes:
        content:  The chunk text (≤ chunk_size characters).
        metadata: Inherits loader metadata plus chunk_index.
                  Example: {"source": "policy.pdf", "page": 2, "chunk_index": 7}
    """

    content: str
    metadata: dict[str, object] = field(default_factory=dict)
