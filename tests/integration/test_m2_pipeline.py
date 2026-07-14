"""
Integration tests for M2: full embed → store pipeline and /ingest endpoint.

These tests use the REAL HuggingFace embedding model and REAL LanceDB writes.
They are slower than unit tests (~5-15s on first run while the model downloads).

Run just integration tests:
    uv run pytest tests/integration/ -v

Interview talking point:
    "The integration test runs the full pipeline end-to-end with real
    components. It proves that the embedding model produces vectors of
    the right shape and that LanceDB actually persists them to disk —
    something mocks can't verify."
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eka.api.main import app
from eka.embedding.huggingface import HuggingFaceEmbedder
from eka.ingestion.chunker import DocumentChunker
from eka.ingestion.loader import DocumentLoader
from eka.ingestion.pipeline import IngestionPipeline, build_pipeline
from eka.retrieval.vector_store import VectorStore

client = TestClient(app)


# ── Helpers ────────────────────────────────────────────────────────────────────


def write_markdown(directory: Path, filename: str, content: str) -> Path:
    path = directory / filename
    path.write_text(content, encoding="utf-8")
    return path


def make_fake_embedder(dim: int = 384) -> MagicMock:
    """
    Return a mock EmbeddingProvider that produces deterministic fake vectors.
    Used in tests that don't need to validate embedding quality —
    only pipeline wiring and storage behaviour.
    """
    embedder = MagicMock()
    embedder.dimension = dim
    embedder.embed.side_effect = lambda texts: (
        np.random.default_rng(42).random((len(texts), dim)).tolist()
    )
    return embedder


# ── Pipeline wiring tests (fake embedder, real LanceDB) ────────────────────────


def test_pipeline_embeds_and_stores_chunks(tmp_path: Path) -> None:
    """Full pipeline must store chunks in LanceDB — count > 0 after run."""
    write_markdown(tmp_path, "doc.md", "Policy content. " * 30)
    db_path = str(tmp_path / "vectordb")

    loader = DocumentLoader()
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=20)
    embedder = make_fake_embedder()
    store = VectorStore(path=db_path, collection_name="test")

    pipeline = IngestionPipeline(
        loader=loader, chunker=chunker, embedder=embedder, vector_store=store
    )
    chunks = pipeline.run(tmp_path)

    assert len(chunks) > 0, "Pipeline returned no chunks"
    assert store.count() == len(chunks), f"Store count {store.count()} != chunk count {len(chunks)}"


def test_pipeline_embed_called_with_all_chunk_texts(tmp_path: Path) -> None:
    """The embedder must be called with every chunk text in one batch."""
    write_markdown(tmp_path, "doc.md", "Content. " * 40)

    loader = DocumentLoader()
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=10)
    embedder = make_fake_embedder()
    store = VectorStore(path=str(tmp_path / "db"), collection_name="test")

    pipeline = IngestionPipeline(
        loader=loader, chunker=chunker, embedder=embedder, vector_store=store
    )
    chunks = pipeline.run(tmp_path)

    embedder.embed.assert_called_once()
    call_texts = embedder.embed.call_args[0][0]
    assert len(call_texts) == len(chunks)


def test_pipeline_idempotent_double_ingest(tmp_path: Path) -> None:
    """Running the pipeline twice on the same docs must not create duplicates."""
    write_markdown(tmp_path, "doc.md", "Some content here. " * 20)
    db_path = str(tmp_path / "vectordb")

    def make_pipeline() -> IngestionPipeline:
        return IngestionPipeline(
            loader=DocumentLoader(),
            chunker=DocumentChunker(chunk_size=200, chunk_overlap=20),
            embedder=make_fake_embedder(),
            vector_store=VectorStore(path=db_path, collection_name="idem_test"),
        )

    chunks_first = make_pipeline().run(tmp_path)
    count_after_first = VectorStore(path=db_path, collection_name="idem_test").count()

    make_pipeline().run(tmp_path)
    count_after_second = VectorStore(path=db_path, collection_name="idem_test").count()

    assert count_after_first == len(chunks_first)
    assert count_after_second == count_after_first, (
        "Second ingest created duplicates: " f"{count_after_second} != {count_after_first}"
    )


def test_pipeline_persist_false_skips_storage(tmp_path: Path) -> None:
    """build_pipeline(persist=False) must return chunks but not write to LanceDB."""
    write_markdown(tmp_path, "doc.md", "Content. " * 20)

    pipeline = build_pipeline(
        chunk_size=200,
        chunk_overlap=20,
        persist=False,
    )
    chunks = pipeline.run(tmp_path)

    assert len(chunks) > 0
    assert pipeline.vector_store is None
    assert pipeline.embedder is None


def test_stored_chunks_have_correct_metadata(tmp_path: Path) -> None:
    """Every stored chunk must have source, page, chunk_index metadata."""
    write_markdown(tmp_path, "policy.md", "Policy text. " * 30)
    db_path = str(tmp_path / "vectordb")

    store = VectorStore(path=db_path, collection_name="meta_test")
    pipeline = IngestionPipeline(
        loader=DocumentLoader(),
        chunker=DocumentChunker(chunk_size=100, chunk_overlap=10),
        embedder=make_fake_embedder(),
        vector_store=store,
    )
    chunks = pipeline.run(tmp_path)

    for chunk in chunks:
        assert "source" in chunk.metadata
        assert "page" in chunk.metadata
        assert "chunk_index" in chunk.metadata


# ── API endpoint tests (mock embedder so tests don't load the real model) ──────


def test_ingest_endpoint_returns_200_with_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /ingest must return 200 when documents are present."""
    write_markdown(tmp_path, "doc.md", "Content. " * 30)

    monkeypatch.setattr("eka.api.routes.settings.data_raw_dir", str(tmp_path))
    monkeypatch.setattr("eka.api.routes.settings.vector_db_path", str(tmp_path / "db"))

    # Patch build_pipeline to use fake embedder (avoid loading real model in API test)
    with patch("eka.api.routes.build_pipeline") as mock_build:
        fake_pipeline = IngestionPipeline(
            loader=DocumentLoader(),
            chunker=DocumentChunker(chunk_size=200, chunk_overlap=20),
            embedder=make_fake_embedder(),
            vector_store=VectorStore(path=str(tmp_path / "db"), collection_name="api_test"),
        )
        mock_build.return_value = fake_pipeline

        response = client.post("/ingest")

    assert response.status_code == 200


def test_ingest_endpoint_response_contains_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /ingest response must contain documents_processed and chunks_created > 0."""
    write_markdown(tmp_path, "doc.md", "Content about the policy. " * 20)

    monkeypatch.setattr("eka.api.routes.settings.data_raw_dir", str(tmp_path))

    with patch("eka.api.routes.build_pipeline") as mock_build:
        fake_pipeline = IngestionPipeline(
            loader=DocumentLoader(),
            chunker=DocumentChunker(chunk_size=200, chunk_overlap=20),
            embedder=make_fake_embedder(),
            vector_store=VectorStore(path=str(tmp_path / "db"), collection_name="api_cnt"),
        )
        mock_build.return_value = fake_pipeline

        response = client.post("/ingest")

    data = response.json()
    assert data["documents_processed"] >= 1
    assert data["chunks_created"] >= 1
    assert "LanceDB" in data["message"]


# ── Real embedding model test (slow — downloads model on first run) ────────────


@pytest.mark.slow
def test_real_embedder_produces_correct_shape() -> None:
    """
    The real HuggingFaceEmbedder must produce 384-dim vectors.

    Marked @pytest.mark.slow — skipped in fast CI, run manually or in
    full integration suite.

    Run with: uv run pytest -m slow tests/integration/test_m2_pipeline.py
    """
    embedder = HuggingFaceEmbedder()
    texts = ["What is the return policy?", "How do I contact support?"]
    vectors = embedder.embed(texts)

    assert len(vectors) == 2
    assert all(len(v) == 384 for v in vectors)
    assert all(isinstance(f, float) for v in vectors for f in v)
