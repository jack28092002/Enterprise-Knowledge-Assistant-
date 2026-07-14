"""
Unit tests for the Evaluator class.

Written BEFORE the implementation (TDD).
The Retriever is mocked so tests run fast, offline, with no LanceDB or embedder.

Interview talking point:
    "I test the evaluator with a mocked retriever so the scoring logic
    is verified in isolation. The retrieval and faithfulness algorithms
    are pure — same inputs always produce the same scores — which makes
    them the easiest things to test in the whole codebase."
"""

from unittest.mock import MagicMock

import pytest

from eka.evaluation.evaluator import Evaluator
from eka.evaluation.models import (
    FaithfulnessReport,
    QAPair,
    RetrievalReport,
)
from eka.retrieval.models import RetrievedChunk

# ── Helpers ────────────────────────────────────────────────────────────────────


def make_pair(
    question: str = "What is the return policy?",
    expected_answer: str = "30 days",
    expected_source: str = "policy.md",
    pair_id: str = "qa-01",
) -> QAPair:
    return QAPair(
        id=pair_id,
        question=question,
        expected_answer=expected_answer,
        expected_source=expected_source,
    )


def make_chunk(source: str = "policy.md", score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        content="Some relevant content.",
        source=source,
        page=0,
        chunk_index=0,
        score=score,
    )


def make_retriever(chunks: list[RetrievedChunk]) -> MagicMock:
    r = MagicMock()
    r.search.return_value = chunks
    return r


# ── Retrieval evaluation ───────────────────────────────────────────────────────


def test_evaluate_retrieval_returns_report() -> None:
    """evaluate_retrieval must return a RetrievalReport instance."""
    ev = Evaluator(retriever=make_retriever([make_chunk("policy.md")]))
    report = ev.evaluate_retrieval([make_pair()])
    assert isinstance(report, RetrievalReport)


def test_evaluate_retrieval_results_count_matches_pairs() -> None:
    """report.results must have one entry per QAPair."""
    pairs = [make_pair(pair_id=f"qa-0{i}") for i in range(3)]
    ev = Evaluator(retriever=make_retriever([make_chunk()]))
    report = ev.evaluate_retrieval(pairs)
    assert len(report.results) == 3


def test_evaluate_retrieval_hit_when_source_matches() -> None:
    """hit must be True when expected_source appears in retrieved chunks."""
    ev = Evaluator(retriever=make_retriever([make_chunk("policy.md")]))
    report = ev.evaluate_retrieval([make_pair(expected_source="policy.md")])
    assert report.results[0].hit is True


def test_evaluate_retrieval_miss_when_source_absent() -> None:
    """hit must be False when expected_source is NOT in retrieved chunks."""
    ev = Evaluator(retriever=make_retriever([make_chunk("other.md")]))
    report = ev.evaluate_retrieval([make_pair(expected_source="policy.md")])
    assert report.results[0].hit is False


def test_evaluate_retrieval_hit_rate_all_hits() -> None:
    """hit_rate must be 1.0 when all questions hit."""
    pairs = [make_pair(expected_source="policy.md") for _ in range(4)]
    ev = Evaluator(retriever=make_retriever([make_chunk("policy.md")]))
    report = ev.evaluate_retrieval(pairs)
    assert report.hit_rate == pytest.approx(1.0)


def test_evaluate_retrieval_hit_rate_no_hits() -> None:
    """hit_rate must be 0.0 when no questions hit."""
    pairs = [make_pair(expected_source="policy.md") for _ in range(4)]
    ev = Evaluator(retriever=make_retriever([make_chunk("wrong.md")]))
    report = ev.evaluate_retrieval(pairs)
    assert report.hit_rate == pytest.approx(0.0)


def test_evaluate_retrieval_hit_rate_partial() -> None:
    """hit_rate must be 0.5 when half the questions hit."""
    call_count = 0

    def alternate_search(*args: object, **kwargs: object) -> list[RetrievedChunk]:
        nonlocal call_count
        call_count += 1
        if call_count % 2 == 1:
            return [make_chunk("policy.md")]  # hit
        return [make_chunk("other.md")]  # miss

    mock_r = MagicMock()
    mock_r.search.side_effect = alternate_search
    ev = Evaluator(retriever=mock_r)

    pairs = [make_pair(expected_source="policy.md") for _ in range(4)]
    report = ev.evaluate_retrieval(pairs)
    assert report.hit_rate == pytest.approx(0.5)


def test_evaluate_retrieval_result_has_retrieved_sources() -> None:
    """Each result must record which sources were actually retrieved."""
    chunks = [make_chunk("a.md"), make_chunk("b.md")]
    ev = Evaluator(retriever=make_retriever(chunks))
    report = ev.evaluate_retrieval([make_pair()])
    assert set(report.results[0].retrieved_sources) == {"a.md", "b.md"}


def test_evaluate_retrieval_empty_pairs_returns_zero_hit_rate() -> None:
    """Empty pairs list must return hit_rate=0.0 without raising."""
    ev = Evaluator(retriever=make_retriever([]))
    report = ev.evaluate_retrieval([])
    assert report.hit_rate == 0.0
    assert report.results == []


def test_evaluate_retrieval_empty_retrieved_chunks_is_miss() -> None:
    """If retrieval returns no chunks, it must be counted as a miss."""
    ev = Evaluator(retriever=make_retriever([]))
    report = ev.evaluate_retrieval([make_pair(expected_source="policy.md")])
    assert report.results[0].hit is False


# ── Faithfulness evaluation ────────────────────────────────────────────────────


def test_evaluate_faithfulness_returns_report() -> None:
    """evaluate_faithfulness must return a FaithfulnessReport instance."""
    ev = Evaluator(retriever=make_retriever([]))
    pairs = [make_pair(expected_answer="30 days")]
    answers = ["You can return within 30 days."]
    report = ev.evaluate_faithfulness(pairs, answers)
    assert isinstance(report, FaithfulnessReport)


def test_evaluate_faithfulness_perfect_score() -> None:
    """Score must be 1.0 when all expected phrases appear in the answer."""
    ev = Evaluator(retriever=make_retriever([]))
    pairs = [make_pair(expected_answer="30 days")]
    answers = ["The return window is 30 days from purchase."]
    report = ev.evaluate_faithfulness(pairs, answers)
    assert report.results[0].score == pytest.approx(1.0)


def test_evaluate_faithfulness_zero_score_empty_answer() -> None:
    """Score must be 0.0 when the answer is empty."""
    ev = Evaluator(retriever=make_retriever([]))
    pairs = [make_pair(expected_answer="30 days")]
    answers = [""]
    report = ev.evaluate_faithfulness(pairs, answers)
    assert report.results[0].score == pytest.approx(0.0)


def test_evaluate_faithfulness_zero_score_wrong_answer() -> None:
    """Score must be 0.0 when none of the expected phrases appear."""
    ev = Evaluator(retriever=make_retriever([]))
    pairs = [make_pair(expected_answer="30 days")]
    answers = ["We do not have a return policy."]
    report = ev.evaluate_faithfulness(pairs, answers)
    assert report.results[0].score == pytest.approx(0.0)


def test_evaluate_faithfulness_partial_score() -> None:
    """Score must be 0.5 when half the expected phrases appear."""
    ev = Evaluator(retriever=make_retriever([]))
    # Two phrases separated by comma
    pairs = [make_pair(expected_answer="30 days, online portal")]
    answers = ["You can return within 30 days."]  # only first phrase present
    report = ev.evaluate_faithfulness(pairs, answers)
    assert report.results[0].score == pytest.approx(0.5)


def test_evaluate_faithfulness_case_insensitive() -> None:
    """Phrase matching must be case-insensitive."""
    ev = Evaluator(retriever=make_retriever([]))
    pairs = [make_pair(expected_answer="30 DAYS")]
    answers = ["The return period is 30 days."]
    report = ev.evaluate_faithfulness(pairs, answers)
    assert report.results[0].score == pytest.approx(1.0)


def test_evaluate_faithfulness_mean_score() -> None:
    """mean_score must be the average of individual scores."""
    ev = Evaluator(retriever=make_retriever([]))
    pairs = [
        make_pair(expected_answer="30 days", pair_id="qa-01"),
        make_pair(expected_answer="60 days", pair_id="qa-02"),
    ]
    answers = [
        "You can return within 30 days.",  # score=1.0
        "We have no such policy.",  # score=0.0
    ]
    report = ev.evaluate_faithfulness(pairs, answers)
    assert report.mean_score == pytest.approx(0.5)


def test_evaluate_faithfulness_records_matched_phrases() -> None:
    """matched_phrases must list which phrases were found."""
    ev = Evaluator(retriever=make_retriever([]))
    pairs = [make_pair(expected_answer="30 days, online portal")]
    answers = ["Return within 30 days via the online portal."]
    report = ev.evaluate_faithfulness(pairs, answers)
    result = report.results[0]
    assert "30 days" in result.matched_phrases
    assert "online portal" in result.matched_phrases


def test_evaluate_faithfulness_records_missing_phrases() -> None:
    """missing_phrases must list which phrases were NOT found."""
    ev = Evaluator(retriever=make_retriever([]))
    pairs = [make_pair(expected_answer="30 days, online portal")]
    answers = ["Return within 30 days."]  # missing 'online portal'
    report = ev.evaluate_faithfulness(pairs, answers)
    assert "online portal" in report.results[0].missing_phrases


def test_evaluate_faithfulness_results_count_matches_pairs() -> None:
    """results must have one entry per QAPair."""
    ev = Evaluator(retriever=make_retriever([]))
    pairs = [make_pair(pair_id=f"qa-0{i}") for i in range(5)]
    answers = ["answer"] * 5
    report = ev.evaluate_faithfulness(pairs, answers)
    assert len(report.results) == 5


def test_report_summary_contains_percentage() -> None:
    """RetrievalReport.summary() must contain a percentage string."""
    ev = Evaluator(retriever=make_retriever([make_chunk("policy.md")]))
    report = ev.evaluate_retrieval([make_pair(expected_source="policy.md")])
    assert "%" in report.summary()
