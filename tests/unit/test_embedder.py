"""
Unit tests for the EmbeddingProvider interface and HuggingFaceEmbedder.

Written BEFORE the implementation (TDD).

We avoid loading the real model in unit tests — that takes ~5s and needs
~90MB download on first run. Instead we mock SentenceTransformer so tests
run fast and work offline.

The integration test (test_m2_pipeline.py) uses the real model.

Interview talking point:
    "I mocked the model in unit tests to keep the suite fast and
    deterministic. The real model is tested once in the integration test —
    that's the right place for I/O-heavy checks."
"""

from unittest.mock import patch

import numpy as np
import pytest

from eka.embedding.base import EmbeddingProvider
from eka.embedding.huggingface import HuggingFaceEmbedder

# ── Fixtures ───────────────────────────────────────────────────────────────────


def make_fake_embeddings(texts: list[str], dim: int = 384) -> np.ndarray:
    """Return a deterministic fake embedding matrix (n_texts x dim)."""
    rng = np.random.default_rng(seed=42)
    return rng.random((len(texts), dim)).astype(np.float32)


@pytest.fixture
def mock_embedder() -> HuggingFaceEmbedder:
    """HuggingFaceEmbedder with the underlying SentenceTransformer mocked out."""
    with patch("eka.embedding.huggingface.SentenceTransformer") as MockST:
        instance = MockST.return_value
        instance.encode.side_effect = lambda texts, **kw: make_fake_embeddings(texts)
        embedder = HuggingFaceEmbedder(model_name="mock-model")
    # patch context has exited but the instance still holds mock encode
    embedder._model = instance  # type: ignore[attr-defined]
    return embedder


# ── Interface compliance ────────────────────────────────────────────────────────


def test_huggingface_embedder_is_embedding_provider(mock_embedder: HuggingFaceEmbedder) -> None:
    """HuggingFaceEmbedder must be an instance of EmbeddingProvider."""
    assert isinstance(mock_embedder, EmbeddingProvider)


# ── embed() output shape ────────────────────────────────────────────────────────


def test_embed_returns_list(mock_embedder: HuggingFaceEmbedder) -> None:
    """embed() must return a list."""
    result = mock_embedder.embed(["hello", "world"])
    assert isinstance(result, list)


def test_embed_one_vector_per_input(mock_embedder: HuggingFaceEmbedder) -> None:
    """embed() must return exactly one vector per input text."""
    texts = ["first", "second", "third"]
    result = mock_embedder.embed(texts)
    assert len(result) == len(texts)


def test_embed_each_vector_is_list_of_floats(mock_embedder: HuggingFaceEmbedder) -> None:
    """Each vector must be a list of floats."""
    result = mock_embedder.embed(["test sentence"])
    assert isinstance(result[0], list)
    assert all(isinstance(v, float) for v in result[0])


def test_embed_vectors_have_correct_dimension(mock_embedder: HuggingFaceEmbedder) -> None:
    """All vectors must have length equal to embedder.dimension (384)."""
    result = mock_embedder.embed(["a", "b", "c"])
    for vec in result:
        assert (
            len(vec) == mock_embedder.dimension
        ), f"Expected dim {mock_embedder.dimension}, got {len(vec)}"


def test_embed_all_vectors_same_dimension(mock_embedder: HuggingFaceEmbedder) -> None:
    """All vectors in one batch must have the same dimension."""
    result = mock_embedder.embed(["short", "a much longer sentence with more words"])
    dims = [len(v) for v in result]
    assert len(set(dims)) == 1, f"Inconsistent dimensions: {dims}"


# ── dimension property ──────────────────────────────────────────────────────────


def test_dimension_property_is_384(mock_embedder: HuggingFaceEmbedder) -> None:
    """all-MiniLM-L6-v2 must report dimension=384."""
    assert mock_embedder.dimension == 384


# ── edge cases ─────────────────────────────────────────────────────────────────


def test_embed_single_text(mock_embedder: HuggingFaceEmbedder) -> None:
    """embed() must handle a single-item list without error."""
    result = mock_embedder.embed(["single sentence"])
    assert len(result) == 1


def test_embed_empty_list_returns_empty_list(mock_embedder: HuggingFaceEmbedder) -> None:
    """embed([]) must return [] without error."""
    result = mock_embedder.embed([])
    assert result == []
