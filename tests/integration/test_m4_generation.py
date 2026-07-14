"""
Integration tests for M4: AnswerGenerator with mocked LLM and
POST /query returning a real answer.

All tests mock the LLM so they run fast and offline.
The @pytest.mark.slow test at the bottom calls the real Ollama instance.

Run slow tests manually after ensuring Ollama is running:
    uv run pytest -m slow tests/integration/test_m4_generation.py

Interview talking point:
    "I test the full /query flow end-to-end but mock the LLM — the
    contract I'm testing is that the endpoint correctly wires retriever
    output into the generator and returns a properly shaped response.
    LLM output quality is tested separately with real Ollama."
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from eka.api.main import app
from eka.generation.generator import AnswerGenerator, AnswerResult
from eka.retrieval.models import RetrievedChunk

client = TestClient(app)


# ── Helpers ────────────────────────────────────────────────────────────────────


def make_chunk(
    content: str = "Policy content.",
    source: str = "policy.pdf",
    page: int = 0,
    score: float = 0.9,
) -> RetrievedChunk:
    return RetrievedChunk(content=content, source=source, page=page, chunk_index=0, score=score)


def make_mock_retriever(chunks: list[RetrievedChunk]) -> MagicMock:
    r = MagicMock()
    r.search.return_value = chunks
    return r


def make_mock_generator(answer: str = "The refund period is 30 days.") -> MagicMock:
    g = MagicMock()
    g.generate.return_value = AnswerResult(
        answer=answer,
        sources=[make_chunk()],
    )
    return g


# ── POST /query endpoint — full M4 flow ────────────────────────────────────────


def test_query_returns_real_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /query must return the LLM-generated answer, not the M3 stub."""
    expected_answer = "Enterprise licenses can be refunded within 60 days."

    with (
        patch("eka.api.routes.build_retriever") as mock_br,
        patch("eka.api.routes.build_generator") as mock_bg,
    ):
        mock_br.return_value = make_mock_retriever([make_chunk()])
        mock_bg.return_value = make_mock_generator(expected_answer)

        response = client.post("/query", json={"question": "What is the refund policy?"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == expected_answer


def test_query_answer_is_not_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """The answer must not contain the M3 'Coming in M4' stub text."""
    with (
        patch("eka.api.routes.build_retriever") as mock_br,
        patch("eka.api.routes.build_generator") as mock_bg,
    ):
        mock_br.return_value = make_mock_retriever([make_chunk()])
        mock_bg.return_value = make_mock_generator("The answer is 42.")

        response = client.post("/query", json={"question": "What is the policy?"})

    assert "M4" not in response.json()["answer"]
    assert "Coming in" not in response.json()["answer"]


def test_query_sources_populated_from_generator() -> None:
    """POST /query sources list must reflect what the generator returns."""
    chunk = make_chunk(content="Refunds take 5 days.", source="policy.pdf", page=1)
    answer_result = AnswerResult(answer="Refunds take 5 days.", sources=[chunk])

    with (
        patch("eka.api.routes.build_retriever") as mock_br,
        patch("eka.api.routes.build_generator") as mock_bg,
    ):
        mock_br.return_value = make_mock_retriever([chunk])
        mock_bg.return_value = MagicMock()
        mock_bg.return_value.generate.return_value = answer_result

        response = client.post("/query", json={"question": "How long do refunds take?"})

    data = response.json()
    assert len(data["sources"]) == 1
    assert data["sources"][0]["filename"] == "policy.pdf"
    assert data["sources"][0]["page"] == 1


def test_query_echoes_question() -> None:
    """POST /query must always echo back the original question."""
    with (
        patch("eka.api.routes.build_retriever") as mock_br,
        patch("eka.api.routes.build_generator") as mock_bg,
    ):
        mock_br.return_value = make_mock_retriever([make_chunk()])
        mock_bg.return_value = make_mock_generator()

        response = client.post("/query", json={"question": "What is the SLA?"})

    assert response.json()["question"] == "What is the SLA?"


def test_query_empty_store_returns_200_with_no_results() -> None:
    """POST /query with empty retrieval must return 200, not crash."""
    with (
        patch("eka.api.routes.build_retriever") as mock_br,
        patch("eka.api.routes.build_generator") as mock_bg,
    ):
        mock_br.return_value = make_mock_retriever([])  # empty store
        mock_bg.return_value = make_mock_generator()

        response = client.post("/query", json={"question": "Anything?"})

    assert response.status_code == 200
    data = response.json()
    assert data["sources"] == []


def test_query_llm_error_returns_500() -> None:
    """POST /query must return HTTP 500 if the LLM provider raises."""
    from eka.generation.ollama import LLMError

    with (
        patch("eka.api.routes.build_retriever") as mock_br,
        patch("eka.api.routes.build_generator") as mock_bg,
    ):
        mock_br.return_value = make_mock_retriever([make_chunk()])
        mock_bg.return_value = MagicMock()
        mock_bg.return_value.generate.side_effect = LLMError("Ollama unreachable")

        response = client.post("/query", json={"question": "What is the policy?"})

    assert response.status_code == 500


def test_query_validation_empty_question_returns_422() -> None:
    """Empty question must still return 422 (Pydantic validation)."""
    response = client.post("/query", json={"question": ""})
    assert response.status_code == 422


# ── Slow: real Ollama end-to-end test ─────────────────────────────────────────


@pytest.mark.slow
def test_real_ollama_generates_answer() -> None:
    """
    Full end-to-end: real retriever mock + real Ollama LLM.
    Requires Ollama running with llama3.2:3b pulled.

    Run with: uv run pytest -m slow tests/integration/test_m4_generation.py
    """
    from eka.config import settings
    from eka.generation.ollama import OllamaProvider

    chunks = [
        make_chunk(
            "Customers may return products within 30 days of purchase for a full refund.",
            source="policy.pdf",
            page=1,
        ),
        make_chunk(
            "Refund requests must be submitted via the online portal.",
            source="policy.pdf",
            page=2,
        ),
    ]

    llm = OllamaProvider(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        timeout=settings.llm_timeout,
    )
    generator = AnswerGenerator(llm=llm)
    result = generator.generate("What is the return policy?", chunks)

    assert isinstance(result.answer, str)
    assert len(result.answer.strip()) > 10, "Expected a substantive answer from Ollama"
    assert result.sources == chunks
