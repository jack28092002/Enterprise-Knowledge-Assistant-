"""
Unit tests for VectorStore (LanceDB-backed).

Uses tmp_path for isolation — each test gets its own fresh LanceDB directory.
No mocking of LanceDB itself: we test against the real library with real
disk writes (into a temp directory that pytest cleans up automatically).

Interview talking point:
    "I test the vector store with real LanceDB writes into tmp_path.
    This gives confidence that the persistence logic actually works —
    not just that the mock was called. Tests are still fast because
    LanceDB creates the index in-process with no network I/O."
"""

from pathlib import Path

import numpy as np
import pytest

from eka.ingestion.models import DocumentChunk
from eka.retrieval.vector_store import VectorStore

# ── Helpers ────────────────────────────────────────────────────────────────────


def make_chunks(n: int, source: str = "doc.md") -> list[DocumentChunk]:
    """Create n DocumentChunk objects with deterministic content."""
    return [
        DocumentChunk(
            content=f"Chunk number {i} from {source}.",
            metadata={"source": source, "page": 0, "chunk_index": i},
        )
        for i in range(n)
    ]


def make_embeddings(n: int, dim: int = 384) -> list[list[float]]:
    """Create n fake float vectors of length dim."""
    rng = np.random.default_rng(seed=0)
    return rng.random((n, dim)).tolist()


# ── Fixtures ───────────────────────────────────────────────────────────────────


@pytest.fixture
def store(tmp_path: Path) -> VectorStore:
    """Fresh VectorStore pointing at a temp directory."""
    return VectorStore(path=str(tmp_path / "vectordb"), collection_name="test_col")


# ── upsert ──────────────────────────────────────────────────────────────────────


def test_upsert_does_not_raise(store: VectorStore) -> None:
    """upsert() must complete without raising an exception."""
    chunks = make_chunks(3)
    embeddings = make_embeddings(3)
    store.upsert(chunks, embeddings)  # must not raise


def test_upsert_increases_count(store: VectorStore) -> None:
    """After upserting N chunks, count() must return N."""
    chunks = make_chunks(5)
    embeddings = make_embeddings(5)
    store.upsert(chunks, embeddings)
    assert store.count() == 5


def test_upsert_is_idempotent(store: VectorStore) -> None:
    """Upserting the same chunks twice must not create duplicates."""
    chunks = make_chunks(4)
    embeddings = make_embeddings(4)
    store.upsert(chunks, embeddings)
    store.upsert(chunks, embeddings)  # second upsert — same ids
    assert store.count() == 4


def test_upsert_multiple_batches(store: VectorStore) -> None:
    """Upserting two different batches must accumulate both."""
    chunks_a = make_chunks(3, source="a.md")
    chunks_b = make_chunks(2, source="b.md")
    store.upsert(chunks_a, make_embeddings(3))
    store.upsert(chunks_b, make_embeddings(2))
    assert store.count() == 5


# ── chunk id format ─────────────────────────────────────────────────────────────


def test_chunk_ids_use_expected_format(store: VectorStore) -> None:
    """
    IDs must follow the format {source}_{page}_{chunk_index}.
    Deterministic IDs are what make upsert idempotent.
    """
    chunks = make_chunks(2, source="policy.pdf")
    store.upsert(chunks, make_embeddings(2))
    ids = store.get_ids()
    assert "policy.pdf_0_0" in ids
    assert "policy.pdf_0_1" in ids


# ── count ───────────────────────────────────────────────────────────────────────


def test_count_empty_store_returns_zero(store: VectorStore) -> None:
    """A fresh store must report count == 0."""
    assert store.count() == 0


# ── reset ───────────────────────────────────────────────────────────────────────


def test_reset_clears_all_entries(store: VectorStore) -> None:
    """After reset(), count() must return 0."""
    store.upsert(make_chunks(3), make_embeddings(3))
    assert store.count() == 3
    store.reset()
    assert store.count() == 0


def test_reset_then_upsert_works(store: VectorStore) -> None:
    """After reset(), new upserts must work normally."""
    store.upsert(make_chunks(2), make_embeddings(2))
    store.reset()
    store.upsert(make_chunks(4), make_embeddings(4))
    assert store.count() == 4


# ── persistence ─────────────────────────────────────────────────────────────────


def test_data_persists_after_reopen(tmp_path: Path) -> None:
    """
    Data written by one VectorStore instance must be readable by a new
    instance pointing at the same path — this tests real disk persistence.
    """
    db_path = str(tmp_path / "persistent_db")
    store1 = VectorStore(path=db_path, collection_name="persist_test")
    store1.upsert(make_chunks(3), make_embeddings(3))

    # Open a brand-new instance at the same path
    store2 = VectorStore(path=db_path, collection_name="persist_test")
    assert store2.count() == 3
