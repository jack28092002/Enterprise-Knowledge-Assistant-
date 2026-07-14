"""
Unit tests for AnswerGenerator and LLMProvider interface.

The LLMProvider (Ollama) is mocked so these tests run fast and offline.
We test that the generator:
  - calls the prompt builder
  - passes the result to the LLM
  - returns an AnswerResult with the correct shape
  - propagates the retrieved chunks as sources

Interview talking point:
    "I mock the LLM in unit tests — not because it's hard to call, but
    because LLM output is non-deterministic. I test the generator's
    *wiring*, not the LLM's *content*. The slow integration test with
    a real Ollama call verifies the whole stack once."
"""

from unittest.mock import MagicMock

import pytest

from eka.generation.base import LLMProvider
from eka.generation.generator import AnswerGenerator, AnswerResult
from eka.retrieval.models import RetrievedChunk

# ── Helpers ────────────────────────────────────────────────────────────────────


def make_chunk(
    content: str = "Some relevant content.",
    source: str = "doc.pdf",
    page: int = 0,
    score: float = 0.9,
) -> RetrievedChunk:
    return RetrievedChunk(content=content, source=source, page=page, chunk_index=0, score=score)


def make_mock_llm(response: str = "This is the LLM answer.") -> MagicMock:
    llm = MagicMock(spec=LLMProvider)
    llm.generate.return_value = response
    return llm


# ── AnswerResult shape ─────────────────────────────────────────────────────────


def test_generate_returns_answer_result() -> None:
    """generate() must return an AnswerResult instance."""
    gen = AnswerGenerator(llm=make_mock_llm())
    result = gen.generate("What is the policy?", [make_chunk()])
    assert isinstance(result, AnswerResult)


def test_answer_result_has_answer_field() -> None:
    """AnswerResult must have a non-empty answer string."""
    gen = AnswerGenerator(llm=make_mock_llm("The answer is 42."))
    result = gen.generate("Question?", [make_chunk()])
    assert isinstance(result.answer, str)
    assert len(result.answer) > 0


def test_answer_result_has_sources_field() -> None:
    """AnswerResult must have a sources list."""
    gen = AnswerGenerator(llm=make_mock_llm())
    result = gen.generate("Question?", [make_chunk()])
    assert isinstance(result.sources, list)


# ── LLM answer propagation ─────────────────────────────────────────────────────


def test_llm_response_becomes_answer() -> None:
    """The LLM's return value must become the answer field."""
    expected = "Refunds take 5 business days."
    gen = AnswerGenerator(llm=make_mock_llm(expected))
    result = gen.generate("How long do refunds take?", [make_chunk()])
    assert result.answer == expected


# ── Sources propagation ────────────────────────────────────────────────────────


def test_sources_match_input_chunks() -> None:
    """sources must contain the same chunks that were passed in."""
    chunks = [
        make_chunk("Content A", source="policy.pdf"),
        make_chunk("Content B", source="manual.pdf"),
    ]
    gen = AnswerGenerator(llm=make_mock_llm())
    result = gen.generate("Question?", chunks)
    assert result.sources == chunks


def test_sources_count_matches_chunks_count() -> None:
    """len(sources) must equal the number of chunks passed in."""
    chunks = [make_chunk(f"Chunk {i}") for i in range(3)]
    gen = AnswerGenerator(llm=make_mock_llm())
    result = gen.generate("Question?", chunks)
    assert len(result.sources) == 3


def test_sources_preserve_order() -> None:
    """Sources must be in the same order as the input chunks (score-ranked)."""
    chunks = [
        make_chunk("High relevance", score=0.95),
        make_chunk("Medium relevance", score=0.70),
        make_chunk("Low relevance", score=0.50),
    ]
    gen = AnswerGenerator(llm=make_mock_llm())
    result = gen.generate("Question?", chunks)
    assert [c.score for c in result.sources] == [0.95, 0.70, 0.50]


# ── LLM interaction ────────────────────────────────────────────────────────────


def test_llm_generate_called_once() -> None:
    """The LLM's generate() must be called exactly once per question."""
    mock_llm = make_mock_llm()
    gen = AnswerGenerator(llm=mock_llm)
    gen.generate("Question?", [make_chunk()])
    mock_llm.generate.assert_called_once()


def test_llm_receives_non_empty_prompt() -> None:
    """The prompt passed to the LLM must be a non-empty string."""
    mock_llm = make_mock_llm()
    gen = AnswerGenerator(llm=mock_llm)
    gen.generate("Question?", [make_chunk()])
    call_args = mock_llm.generate.call_args
    prompt = call_args[0][0] if call_args[0] else call_args[1].get("prompt", "")
    assert isinstance(prompt, str)
    assert len(prompt.strip()) > 0


def test_llm_prompt_contains_question() -> None:
    """The prompt passed to the LLM must include the question."""
    mock_llm = make_mock_llm()
    gen = AnswerGenerator(llm=mock_llm)
    question = "What is the enterprise refund policy?"
    gen.generate(question, [make_chunk()])
    prompt = mock_llm.generate.call_args[0][0]
    assert question in prompt


def test_llm_prompt_contains_chunk_content() -> None:
    """The prompt passed to the LLM must include the chunk text."""
    mock_llm = make_mock_llm()
    gen = AnswerGenerator(llm=mock_llm)
    chunk = make_chunk("Unique content XYZ-789.")
    gen.generate("Question?", [chunk])
    prompt = mock_llm.generate.call_args[0][0]
    assert "Unique content XYZ-789." in prompt


# ── Edge cases ─────────────────────────────────────────────────────────────────


def test_generate_with_no_chunks() -> None:
    """generate() with empty chunks list must not raise."""
    gen = AnswerGenerator(llm=make_mock_llm("No context available."))
    result = gen.generate("Question?", [])
    assert isinstance(result, AnswerResult)
    assert result.sources == []


def test_generate_with_empty_llm_response() -> None:
    """generate() must handle an empty LLM response gracefully."""
    gen = AnswerGenerator(llm=make_mock_llm(""))
    result = gen.generate("Question?", [make_chunk()])
    assert isinstance(result.answer, str)  # empty string is fine


# ── LLMProvider interface ──────────────────────────────────────────────────────


def test_llm_provider_is_abstract() -> None:
    """LLMProvider cannot be instantiated directly (it's an ABC)."""
    with pytest.raises(TypeError):
        LLMProvider()  # type: ignore[abstract]
