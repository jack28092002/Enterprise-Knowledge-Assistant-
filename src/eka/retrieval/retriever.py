"""
Retriever: semantic similarity search over the vector store.

This is the only class that knows about both the embedding model and the
vector store. It is the natural seam point for future enhancements:
  - Hybrid BM25 + vector search → modify this class, nothing else changes
  - Re-ranking layer → add a rerank() call after search(), same interface
  - Query expansion → pre-process the query here before embedding

The Generator (M4) will call Retriever.search() and receive a list of
RetrievedChunk objects — it never touches LanceDB or the embedder directly.

Interview talking point:
    "The Retriever is the only component that knows both the embedding
    model and the vector store. Every other layer (generation, evaluation,
    API) depends on RetrievedChunk — a plain dataclass. This means I can
    swap the whole retrieval strategy without touching the generator."
"""

import logging
from typing import Any

from eka.embedding.base import EmbeddingProvider
from eka.retrieval.models import RetrievedChunk
from eka.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """
    Embeds a query and searches the vector store for the most relevant chunks.

    Args:
        embedder:     Any EmbeddingProvider implementation (HuggingFace, Bedrock…)
        vector_store: The VectorStore instance to search against.
    """

    def __init__(self, embedder: EmbeddingProvider, vector_store: VectorStore) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    def search(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """
        Find the top-K chunks most semantically similar to the query.

        Steps:
            1. Embed the query with the same model used during ingestion.
               Using a different model would produce incompatible vector
               spaces and meaningless distances.
            2. Search LanceDB for the nearest top_k vectors.
            3. Convert raw result dicts to RetrievedChunk objects.
            4. Compute score = 1 - distance  (higher = more relevant).
            5. Return sorted by score descending.

        Args:
            query:  The user's natural-language question.
            top_k:  Maximum number of chunks to return. Defaults to 4.

        Returns:
            List of RetrievedChunk, sorted by relevance (highest first).
            Returns [] if the vector store is empty or query produces no hits.
        """
        logger.debug("Retriever.search: query=%r top_k=%d", query, top_k)

        # Step 1 — embed the query
        # embed() takes a list; we pass a single-item list and take index 0
        query_vectors = self.embedder.embed([query])
        if not query_vectors:
            logger.warning("Embedder returned empty result for query %r", query)
            return []
        query_vector = query_vectors[0]

        # Step 2 — search the vector store
        raw_results: list[dict[str, Any]] = self.vector_store.search(
            query_vector=query_vector,
            top_k=top_k,
        )

        if not raw_results:
            logger.info("Retriever: no results for query %r", query)
            return []

        # Step 3+4 — convert and score
        chunks: list[RetrievedChunk] = []
        for row in raw_results:
            # LanceDB cosine distance: 0 = identical, up to 2 = opposite.
            # We clamp to [0, 1] before inverting so score is always in [0, 1].
            distance = float(row.get("_distance", 1.0))
            distance = max(0.0, min(1.0, distance))
            score = round(1.0 - distance, 6)

            chunks.append(
                RetrievedChunk(
                    content=str(row.get("text", "")),
                    source=str(row.get("source", "")),
                    page=int(str(row.get("page", 0))),
                    chunk_index=int(str(row.get("chunk_index", 0))),
                    score=score,
                )
            )

        # Step 5 — sort highest score first, then enforce top_k as a safety cap
        # (LanceDB enforces this in production; the cap guards against mock behaviour in tests)
        chunks.sort(key=lambda c: c.score, reverse=True)
        chunks = chunks[:top_k]

        logger.info(
            "Retriever: query=%r → %d chunks (top score=%.3f)",
            query,
            len(chunks),
            chunks[0].score if chunks else 0.0,
        )
        return chunks
