"""
Unit tests for the prompt builder.

build_prompt() is a pure function — no mocks needed, no external calls.
We just call it with known inputs and assert on the output string.

This is the most important test file in M4. The prompt is exactly what
the LLM sees — getting it wrong causes hallucination or ignored context.

Interview talking point:
    "I test the prompt template as a pure function. If the LLM starts
    ignoring context or hallucinating, the first thing I check is whether
    the prompt structure changed. Having a test that pins the exact format
    makes regressions immediately visible."
"""

from eka.generation.prompt import build_prompt
from eka.retrieval.models import RetrievedChunk

# ── Helpers ────────────────────────────────────────────────────────────────────


def make_chunk(
    content: str,
    source: str = "doc.pdf",
    page: int = 0,
    chunk_index: int = 0,
    score: float = 0.9,
) -> RetrievedChunk:
    return RetrievedChunk(
        content=content,
        source=source,
        page=page,
        chunk_index=chunk_index,
        score=score,
    )


# ── Output type ────────────────────────────────────────────────────────────────


def test_build_prompt_returns_string() -> None:
    """build_prompt must return a string."""
    chunks = [make_chunk("Some content.")]
    result = build_prompt("What is the policy?", chunks)
    assert isinstance(result, str)


def test_build_prompt_nonempty() -> None:
    """build_prompt must return a non-empty string."""
    chunks = [make_chunk("Some content.")]
    result = build_prompt("What is the policy?", chunks)
    assert len(result.strip()) > 0


# ── Question injection ─────────────────────────────────────────────────────────


def test_prompt_contains_question() -> None:
    """The question must appear verbatim in the prompt."""
    question = "What is the return policy for enterprise licenses?"
    chunks = [make_chunk("Policy content here.")]
    result = build_prompt(question, chunks)
    assert question in result


# ── Context injection ──────────────────────────────────────────────────────────


def test_prompt_contains_chunk_content() -> None:
    """Each chunk's text must appear in the prompt."""
    chunks = [
        make_chunk("Customers may return within 30 days."),
        make_chunk("Refunds are processed in 5 business days."),
    ]
    result = build_prompt("What is the refund policy?", chunks)
    assert "Customers may return within 30 days." in result
    assert "Refunds are processed in 5 business days." in result


def test_prompt_contains_source_filename() -> None:
    """Each chunk's source filename must appear in the prompt."""
    chunks = [make_chunk("Content.", source="policy.pdf")]
    result = build_prompt("Question?", chunks)
    assert "policy.pdf" in result


def test_prompt_contains_page_number() -> None:
    """Each chunk's page number must appear in the prompt."""
    chunks = [make_chunk("Content.", page=3)]
    result = build_prompt("Question?", chunks)
    assert "3" in result


# ── Citation numbering ─────────────────────────────────────────────────────────


def test_prompt_has_citation_marker_for_first_chunk() -> None:
    """First chunk must be labelled [1]."""
    chunks = [make_chunk("First chunk content.")]
    result = build_prompt("Question?", chunks)
    assert "[1]" in result


def test_prompt_has_citation_markers_for_all_chunks() -> None:
    """Every chunk must have a numbered citation marker."""
    chunks = [make_chunk(f"Chunk {i}") for i in range(4)]
    result = build_prompt("Question?", chunks)
    for i in range(1, 5):
        assert f"[{i}]" in result, f"Missing citation [{i}] in prompt"


def test_citation_numbers_are_sequential() -> None:
    """Citation labels must be [1], [2], [3] — not [0]-indexed."""
    chunks = [make_chunk("A"), make_chunk("B"), make_chunk("C")]
    result = build_prompt("Q?", chunks)
    assert "[1]" in result
    assert "[2]" in result
    assert "[3]" in result
    assert "[0]" not in result


# ── Grounding instruction ──────────────────────────────────────────────────────


def test_prompt_contains_grounding_instruction() -> None:
    """The prompt must instruct the LLM to answer only from the context."""
    chunks = [make_chunk("Some content.")]
    result = build_prompt("Question?", chunks)
    # At least one of these grounding phrases must be present
    grounding_phrases = ["only", "context", "provided"]
    assert any(
        phrase.lower() in result.lower() for phrase in grounding_phrases
    ), f"No grounding instruction found in prompt:\n{result[:300]}"


# ── Empty chunks edge case ─────────────────────────────────────────────────────


def test_prompt_with_no_chunks_still_contains_question() -> None:
    """Even with no context chunks, the question must still appear."""
    result = build_prompt("What is the policy?", [])
    assert "What is the policy?" in result


def test_prompt_with_no_chunks_does_not_crash() -> None:
    """build_prompt([]) must return a string without raising."""
    result = build_prompt("Any question?", [])
    assert isinstance(result, str)
