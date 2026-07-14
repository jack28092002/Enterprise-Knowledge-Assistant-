"""
Data models for the retrieval layer.

Plain dataclasses — no LanceDB, no pydantic, no embedding dependency.
Importable by any layer (generation, evaluation, API) without pulling
in retrieval internals.

Interview talking point:
    "RetrievedChunk is the contract between the retriever and the
    generator. Both sides depend on this dataclass, not on each other.
    Swapping the retriever implementation (e.g. adding BM25 hybrid
    search) doesn't require touching the generation layer at all."
"""

from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    """
    A single chunk returned by the Retriever after similarity search.

    Attributes:
        content:     The chunk text to be injected into the LLM prompt.
        source:      Source document filename (e.g. "policy.pdf").
        page:        0-indexed page number within the source document.
        chunk_index: Position of this chunk within that page's chunks.
        score:       Similarity score in [0, 1].
                     1.0 = identical meaning, 0.0 = completely unrelated.
                     Computed as: 1 - cosine_distance returned by LanceDB.
                     Higher is better — results are returned sorted
                     descending by score.
    """

    content: str
    source: str
    page: int
    chunk_index: int
    score: float
