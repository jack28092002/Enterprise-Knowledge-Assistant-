"""
HuggingFace sentence-transformers embedding provider.

Default model: sentence-transformers/all-MiniLM-L6-v2
    - 384-dimensional vectors
    - ~90MB model weights (downloaded once, cached at ~/.cache/huggingface/)
    - Runs on CPU — no GPU required
    - Well-benchmarked for semantic similarity tasks

Why this model?
    It sits in the sweet spot of quality vs speed for a dev/demo project.
    384 dimensions means embeddings are small and fast to index/search.
    The model is the industry-standard baseline for RAG benchmarks.
    See ADR-003 for full justification.

Interview talking point:
    "I load the model once in __init__ and reuse it for all embed() calls.
    Loading takes ~1-2s; inference on a batch is milliseconds. The pipeline
    calls embed() once per ingest run, so the load cost is amortised."
"""

import logging

import numpy as np
from sentence_transformers import SentenceTransformer

from eka.embedding.base import EmbeddingProvider

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_DEFAULT_DIMENSION = 384


class HuggingFaceEmbedder(EmbeddingProvider):
    """
    Embedding provider backed by a HuggingFace sentence-transformers model.

    Args:
        model_name: HuggingFace model identifier.
                    Defaults to all-MiniLM-L6-v2 (384-dim, CPU-friendly).
    """

    def __init__(self, model_name: str = _DEFAULT_MODEL) -> None:
        self._model_name = model_name
        logger.info("Loading embedding model '%s' ...", model_name)
        self._model = SentenceTransformer(model_name)
        logger.info("Embedding model loaded.")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of texts using the loaded sentence-transformers model.

        Texts are processed in a single batch — sentence-transformers
        handles internal batching automatically for large lists.

        Args:
            texts: Strings to embed. Empty list returns [].

        Returns:
            List of float vectors (one per text), each of length self.dimension.
        """
        if not texts:
            return []

        logger.debug("Embedding %d texts with '%s'", len(texts), self._model_name)

        # encode() returns np.ndarray of shape (n_texts, dimension)
        vectors: np.ndarray = self._model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        # Convert to plain Python list[list[float]] — no numpy in the interface
        return [row.tolist() for row in vectors]

    @property
    def dimension(self) -> int:
        """Embedding vector length. 384 for all-MiniLM-L6-v2."""
        return _DEFAULT_DIMENSION
