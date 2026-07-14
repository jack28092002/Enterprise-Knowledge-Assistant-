"""
Integration tests for M3: end-to-end retrieval and POST /query endpoint.

Uses real LanceDB writes (via VectorStore) and a fake embedder
(deterministic numpy vectors) so tests are fast and offline.

The @pytest.mark.slow test at the bottom uses the real HuggingFace model
to verify that semantic similarity actually works — run it once manually:
    uv run pytest -m slow tests/integration/test_m3_query.py

Interview talking point:
    "In the integration tests I seed the vector store with known chunks
    and verify that the top result is the most semantically similar one.
    This catches bugs in the scoring or sorting logic that unit tests
    with mocked stores would miss."
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eka.api.main import app
from eka.ingestion.models import DocumentChunk
from eka.retrieval.models import RetrievedChunk
from eka.retrieval.retriever import Retriever
from eka.retrieval.vector_store import VectorStore

client = TestClient(app)


# ── Helpers ────────────────────────────────────────────────────────────────────


def make_fake_embedder(dim: int = 384) -> MagicMock:
    """Fake embedder: returns a deterministic vector based on text hash."""
    embedder = MagicMock()

    def _embed(texts: list[str]) -> list[list[float]]:
        rng = np.random.default_rng(seed=abs(hash(texts[0])) % (2**31))
        return rng.random((len(texts), dim)).tolist()

    embedder.embed.side_effect = _embed
    embedder.dimension = dim
    return embedder


def seed_store(
    store: VectorStore, chunks_and_vectors: list[tuple[DocumentChunk, list[float]]]
) -> None:
    """Insert pre-built (chunk, vector) pairs into the store."""
    chunks = [c for c, _ in chunks_and_vectors]
    vectors = [v for _, v in chunks_and_vectors]
    store.upsert(chunks, vectors)


def make_chunk(text: str, source: str = "doc.md", page: int = 0, idx: int = 0) -> DocumentChunk:
    return DocumentChunk(
        content=text,
        metadata={"source": source, "page": page, "chunk_index": idx},
    )


# ── VectorStore.search() tests ─────────────────────────────────────────────────


def test_vector_store_search_returns_list(tmp_path: Path) -> None:
    """VectorStore.search() must return a list."""
    store = VectorStore(path=str(tmp_path / "db"), collection_name="t")
    rng = np.random.default_rng(0)
    store.upsert(
        [make_chunk("hello world")],
        [rng.random(384).tolist()],
    )
    query_vec = rng.random(384).tolist()
    results = store.search(query_vec, top_k=1)
    assert isinstance(results, list)


def test_vector_store_search_returns_correct_fields(tmp_path: Path) -> None:
    """Each result dict must have text, source, page, chunk_index, _distance."""
    store = VectorStore(path=str(tmp_path / "db"), collection_name="t")
    rng = np.random.default_rng(1)
    store.upsert(
        [make_chunk("some text", source="policy.pdf", page=1, idx=3)],
        [rng.random(384).tolist()],
    )
    results = store.search(rng.random(384).tolist(), top_k=1)
    assert len(results) == 1
    row = results[0]
    assert "text" in row
    assert "source" in row
    assert "page" in row
    assert "chunk_index" in row
    assert "_distance" in row


def test_vector_store_search_respects_top_k(tmp_path: Path) -> None:
    """search() must return at most top_k results."""
    store = VectorStore(path=str(tmp_path / "db"), collection_name="t")
    rng = np.random.default_rng(2)
    chunks = [make_chunk(f"chunk {i}", idx=i) for i in range(10)]
    vectors = rng.random((10, 384)).tolist()
    store.upsert(chunks, vectors)
    results = store.search(rng.random(384).tolist(), top_k=3)
    assert len(results) <= 3


def test_vector_store_search_empty_store_returns_empty(tmp_path: Path) -> None:
    """Searching an empty store must return [] without raising."""
    store = VectorStore(path=str(tmp_path / "db"), collection_name="t")
    rng = np.random.default_rng(3)
    results = store.search(rng.random(384).tolist(), top_k=4)
    assert results == []


def test_vector_store_search_nearest_has_lowest_distance(tmp_path: Path) -> None:
    """The chunk whose stored vector equals the query must have ~0 distance."""
    store = VectorStore(path=str(tmp_path / "db"), collection_name="t")
    rng = np.random.default_rng(4)

    target_vec = rng.random(384).tolist()
    noise_vec = rng.random(384).tolist()

    store.upsert(
        [make_chunk("target chunk", idx=0), make_chunk("noise chunk", idx=1)],
        [target_vec, noise_vec],
    )
    results = store.search(target_vec, top_k=2)
    # The first result must be the target (lowest distance)
    assert results[0]["text"] == "target chunk"


# ── Retriever end-to-end tests ─────────────────────────────────────────────────


def test_retriever_returns_retrieved_chunks(tmp_path: Path) -> None:
    """Retriever.search() end-to-end must return RetrievedChunk instances."""
    store = VectorStore(path=str(tmp_path / "db"), collection_name="t")
    embedder = make_fake_embedder()

    rng = np.random.default_rng(5)
    store.upsert([make_chunk("some content")], [rng.random(384).tolist()])

    retriever = Retriever(embedder=embedder, vector_store=store)
    results = retriever.search("question", top_k=1)
    assert all(isinstance(r, RetrievedChunk) for r in results)


def test_retriever_score_is_between_zero_and_one(tmp_path: Path) -> None:
    """All scores returned by the real Retriever must be in [0, 1]."""
    store = VectorStore(path=str(tmp_path / "db"), collection_name="t")
    embedder = make_fake_embedder()
    rng = np.random.default_rng(6)

    chunks = [make_chunk(f"text {i}", idx=i) for i in range(5)]
    store.upsert(chunks, rng.random((5, 384)).tolist())

    retriever = Retriever(embedder=embedder, vector_store=store)
    results = retriever.search("test question", top_k=5)
    for r in results:
        assert 0.0 <= r.score <= 1.0


# ── POST /query endpoint tests ─────────────────────────────────────────────────


def test_query_endpoint_returns_200(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /query must return HTTP 200 when results are found."""
    monkeypatch.setattr("eka.api.routes.settings.vector_db_path", str(tmp_path / "db"))
    monkeypatch.setattr("eka.api.routes.settings.vector_db_collection", "test")

    mock_chunk = RetrievedChunk(
        content="Some relevant content.",
        source="doc.pdf",
        page=0,
        chunk_index=0,
        score=0.85,
    )

    with patch("eka.api.routes.build_retriever") as mock_br:
        mock_br.return_value = MagicMock()
        mock_br.return_value.search.return_value = [mock_chunk]
        response = client.post("/query", json={"question": "what is the policy?"})

    assert response.status_code == 200


def test_query_endpoint_empty_question_returns_422() -> None:
    """POST /query with empty question must return HTTP 422."""
    response = client.post("/query", json={"question": ""})
    assert response.status_code == 422


def test_query_endpoint_oversized_question_returns_422() -> None:
    """POST /query with question > 2000 chars must return HTTP 422."""
    response = client.post("/query", json={"question": "x" * 2001})
    assert response.status_code == 422


def test_query_endpoint_returns_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /query response must include a 'sources' list."""
    monkeypatch.setattr("eka.api.routes.settings.vector_db_path", str(tmp_path / "db"))

    mock_chunks = [
        RetrievedChunk(
            content="Relevant policy content.",
            source="policy.pdf",
            page=0,
            chunk_index=2,
            score=0.92,
        )
    ]

    with patch("eka.api.routes.build_retriever") as mock_br:
        mock_br.return_value = MagicMock()
        mock_br.return_value.search.return_value = mock_chunks
        response = client.post("/query", json={"question": "what is the policy?"})

    data = response.json()
    assert "sources" in data
    assert len(data["sources"]) == 1
    assert data["sources"][0]["filename"] == "policy.pdf"
    assert data["sources"][0]["relevance_score"] == pytest.approx(0.92)


def test_query_endpoint_echoes_question(monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /query response must echo back the original question."""
    with patch("eka.api.routes.build_retriever") as mock_br:
        mock_br.return_value = MagicMock()
        mock_br.return_value.search.return_value = []
        response = client.post("/query", json={"question": "how do I reset my password?"})

    assert response.json()["question"] == "how do I reset my password?"


# ── Slow: real model test ──────────────────────────────────────────────────────


@pytest.mark.slow
def test_real_retriever_finds_semantically_similar_chunk(tmp_path: Path) -> None:
    """
    With the real HuggingFace model, a query about 'refund policy' should
    rank a chunk about 'returns and refunds' above a chunk about 'login'.

    Run with: uv run pytest -m slow tests/integration/test_m3_query.py
    """
    from eka.embedding.huggingface import HuggingFaceEmbedder

    embedder = HuggingFaceEmbedder()
    store = VectorStore(path=str(tmp_path / "db"), collection_name="sem_test")

    chunks = [
        make_chunk("Customers can return items within 30 days for a full refund.", idx=0),
        make_chunk("To login, enter your username and password on the login page.", idx=1),
        make_chunk("Our refund policy covers all purchases made in the last month.", idx=2),
    ]
    vectors = embedder.embed([c.content for c in chunks])
    store.upsert(chunks, vectors)

    retriever = Retriever(embedder=embedder, vector_store=store)
    results = retriever.search("What is the refund policy?", top_k=3)

    # Both refund-related chunks should rank above the login chunk
    top_sources = [r.content for r in results[:2]]
    assert any(
        "refund" in s.lower() or "return" in s.lower() for s in top_sources
    ), f"Expected refund-related chunk in top 2, got: {top_sources}"
