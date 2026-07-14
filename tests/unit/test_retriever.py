"""
Unit tests for the Retriever class.

Written BEFORE the implementation (TDD).

The VectorStore and EmbeddingProvider are both mocked so these tests
run fast, offline, and with zero disk I/O.

Key things being tested:
    - Retriever.search() returns RetrievedChunk instances
    - Score is correctly computed (1 - distance)
    - top_k is respected
    - Results are sorted by score descending
    - Empty store returns empty list (no exception)
    - Single-result case works

Interview talking point:
    "I mock both the embedder and the vector store in unit tests.
    The unit tests verify the Retriever's own logic — scoring, sorting,
    type conversion. The integration test (test_m3_query.py) verifies
    the full pipeline with real components."
"""

from unittest.mock import MagicMock

import pytest

from eka.retrieval.models import RetrievedChunk
from eka.retrieval.retriever import Retriever

# ── Helpers ────────────────────────────────────────────────────────────────────


def make_search_row(
    text: str,
    source: str,
    page: int,
    chunk_index: int,
    distance: float,
) -> dict:
    """Build a dict that mimics one row from VectorStore.search()."""
    return {
        "text": text,
        "source": source,
        "page": page,
        "chunk_index": chunk_index,
        "_distance": distance,
    }


# ── Fixtures ───────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_embedder() -> MagicMock:
    """Returns a fake 384-dim vector for any text."""
    embedder = MagicMock()
    embedder.embed.return_value = [[0.1] * 384]
    return embedder


@pytest.fixture
def mock_store() -> MagicMock:
    """VectorStore mock with 3 pre-seeded results at known distances."""
    store = MagicMock()
    store.search.return_value = [
        make_search_row("Most relevant content.", "doc.pdf", 0, 2, 0.05),
        make_search_row("Somewhat relevant.", "doc.pdf", 0, 5, 0.40),
        make_search_row("Least relevant content.", "other.pdf", 1, 0, 0.80),
    ]
    return store


@pytest.fixture
def retriever(mock_embedder: MagicMock, mock_store: MagicMock) -> Retriever:
    return Retriever(embedder=mock_embedder, vector_store=mock_store)


# ── search() return type ────────────────────────────────────────────────────────


def test_search_returns_list(retriever: Retriever) -> None:
    """search() must return a list."""
    results = retriever.search("test query", top_k=3)
    assert isinstance(results, list)


def test_search_returns_retrieved_chunk_instances(retriever: Retriever) -> None:
    """Every item in the result must be a RetrievedChunk."""
    results = retriever.search("test query", top_k=3)
    assert all(isinstance(r, RetrievedChunk) for r in results)


# ── top_k enforcement ──────────────────────────────────────────────────────────


def test_search_respects_top_k(mock_embedder: MagicMock) -> None:
    """search() must not return more than top_k results."""
    store = MagicMock()
    store.search.return_value = [
        make_search_row(f"chunk {i}", "doc.pdf", 0, i, 0.1 * i) for i in range(10)
    ]
    r = Retriever(embedder=mock_embedder, vector_store=store)
    results = r.search("query", top_k=3)
    assert len(results) <= 3


def test_search_passes_top_k_to_store(retriever: Retriever, mock_store: MagicMock) -> None:
    """The retriever must forward top_k to vector_store.search()."""
    retriever.search("anything", top_k=2)
    call_kwargs = mock_store.search.call_args
    # top_k must be passed either as positional arg [1] or as keyword
    assert call_kwargs is not None
    args, kwargs = call_kwargs
    passed_k = kwargs.get("top_k") or (args[1] if len(args) > 1 else None)
    assert passed_k == 2


# ── Score computation ──────────────────────────────────────────────────────────


def test_score_is_one_minus_distance(retriever: Retriever, mock_store: MagicMock) -> None:
    """score must equal 1 - _distance for each result."""
    mock_store.search.return_value = [
        make_search_row("chunk", "doc.pdf", 0, 0, 0.25),
    ]
    results = retriever.search("query", top_k=1)
    assert abs(results[0].score - (1 - 0.25)) < 1e-6


def test_scores_are_between_zero_and_one(retriever: Retriever) -> None:
    """All scores must be in the range [0, 1]."""
    results = retriever.search("query", top_k=3)
    for r in results:
        assert 0.0 <= r.score <= 1.0, f"Score out of range: {r.score}"


# ── Result ordering ────────────────────────────────────────────────────────────


def test_results_sorted_by_score_descending(retriever: Retriever) -> None:
    """Results must be ordered highest score first (most relevant first)."""
    results = retriever.search("query", top_k=3)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True), f"Not sorted: {scores}"


# ── Metadata propagation ───────────────────────────────────────────────────────


def test_retrieved_chunk_has_correct_source(retriever: Retriever, mock_store: MagicMock) -> None:
    """source field must match what was stored."""
    mock_store.search.return_value = [
        make_search_row("text", "policy.pdf", 2, 7, 0.1),
    ]
    results = retriever.search("query", top_k=1)
    assert results[0].source == "policy.pdf"


def test_retrieved_chunk_has_correct_page(retriever: Retriever, mock_store: MagicMock) -> None:
    """page field must match what was stored."""
    mock_store.search.return_value = [
        make_search_row("text", "policy.pdf", 2, 7, 0.1),
    ]
    results = retriever.search("query", top_k=1)
    assert results[0].page == 2


def test_retrieved_chunk_has_correct_chunk_index(
    retriever: Retriever, mock_store: MagicMock
) -> None:
    """chunk_index field must match what was stored."""
    mock_store.search.return_value = [
        make_search_row("text", "policy.pdf", 2, 7, 0.1),
    ]
    results = retriever.search("query", top_k=1)
    assert results[0].chunk_index == 7


def test_retrieved_chunk_content_matches(retriever: Retriever, mock_store: MagicMock) -> None:
    """content field must match the stored chunk text."""
    mock_store.search.return_value = [
        make_search_row("the actual text content", "doc.md", 0, 0, 0.2),
    ]
    results = retriever.search("query", top_k=1)
    assert results[0].content == "the actual text content"


# ── Embedder interaction ───────────────────────────────────────────────────────


def test_embedder_called_with_query_text(retriever: Retriever, mock_embedder: MagicMock) -> None:
    """The embedder must be called with the query string."""
    retriever.search("what is the refund policy?", top_k=2)
    mock_embedder.embed.assert_called_once_with(["what is the refund policy?"])


# ── Edge cases ─────────────────────────────────────────────────────────────────


def test_empty_store_returns_empty_list(mock_embedder: MagicMock) -> None:
    """An empty vector store must return [] without raising."""
    store = MagicMock()
    store.search.return_value = []
    r = Retriever(embedder=mock_embedder, vector_store=store)
    results = r.search("any query", top_k=4)
    assert results == []


def test_fewer_results_than_top_k(mock_embedder: MagicMock) -> None:
    """If the store has fewer chunks than top_k, return what's available."""
    store = MagicMock()
    store.search.return_value = [
        make_search_row("only chunk", "doc.pdf", 0, 0, 0.1),
    ]
    r = Retriever(embedder=mock_embedder, vector_store=store)
    results = r.search("query", top_k=10)
    assert len(results) == 1
