"""
RAG Evaluator: measures retrieval hit rate and answer faithfulness.

Two independent scoring methods — run separately or together:

  evaluate_retrieval()   — no LLM needed, runs in ~1s
      For each test pair: did the expected source document appear
      in the top-K retrieved chunks? Binary hit/miss per question.

  evaluate_faithfulness() — LLM answer required as input
      For each test pair: do the expected key phrases appear
      (case-insensitive) in the generated answer?
      Score = matching_phrases / total_phrases.

Why a custom rubric instead of RAGAS?
    RAGAS calls a second LLM (GPT-4) to judge faithfulness — that adds
    cost, latency, and a network dependency. For a 5–10 pair eval set,
    a keyword rubric is more transparent, faster, and fully explainable
    in an interview. Upgrading to RAGAS in production (1000+ pairs) is
    a one-class change behind the same interface.

Interview talking point:
    "I separated retrieval eval from faithfulness eval. Retrieval runs
    in ~1 second with no LLM. If hit rate drops after a config change,
    I know the problem is in embedding or chunking before even touching
    the LLM. That isolation is worth more than a combined RAGAS score
    for debugging."
"""

import logging
import re

from eka.evaluation.models import (
    FaithfulnessReport,
    FaithfulnessResult,
    QAPair,
    RetrievalReport,
    RetrievalResult,
)
from eka.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)

# Separators used to split a multi-phrase expected_answer string
# e.g. "30 days, online portal" -> ["30 days", "online portal"]
_PHRASE_SEP = re.compile(r"[,;]+")


def _split_phrases(expected_answer: str) -> list[str]:
    """Split expected_answer into individual key phrases, stripped of whitespace."""
    return [p.strip() for p in _PHRASE_SEP.split(expected_answer) if p.strip()]


class Evaluator:
    """
    Evaluates RAG pipeline quality against a set of ground-truth QAPairs.

    Args:
        retriever: A configured Retriever instance (same one used in production).
        top_k:     Number of chunks to retrieve per question. Default 4.
    """

    def __init__(self, retriever: Retriever, top_k: int = 4) -> None:
        self.retriever = retriever
        self.top_k = top_k

    # ── Retrieval evaluation ───────────────────────────────────────────────────

    def evaluate_retrieval(self, pairs: list[QAPair]) -> RetrievalReport:
        """
        Measure retrieval hit rate across all test pairs.

        For each pair, retrieves the top-K chunks and checks whether
        the expected_source filename appears in any of them.

        Args:
            pairs: List of QAPair objects to evaluate.

        Returns:
            RetrievalReport with per-question results and overall hit_rate.
        """
        if not pairs:
            logger.info("Retrieval eval: no pairs provided, returning empty report")
            return RetrievalReport(results=[], hit_rate=0.0)

        results: list[RetrievalResult] = []

        for pair in pairs:
            try:
                chunks = self.retriever.search(pair.question, top_k=self.top_k)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Retrieval failed for '%s': %s — counting as miss", pair.question, exc
                )
                chunks = []

            retrieved_sources = [c.source for c in chunks]
            hit = pair.expected_source in retrieved_sources

            results.append(
                RetrievalResult(
                    question=pair.question,
                    hit=hit,
                    retrieved_sources=retrieved_sources,
                    expected_source=pair.expected_source,
                )
            )

            logger.debug(
                "Retrieval [%s]: %s — retrieved: %s",
                "HIT " if hit else "MISS",
                pair.id,
                retrieved_sources,
            )

        hit_count = sum(1 for r in results if r.hit)
        hit_rate = hit_count / len(results)

        logger.info(
            "Retrieval eval complete: %d/%d hits (%.1f%%)",
            hit_count,
            len(results),
            hit_rate * 100,
        )
        return RetrievalReport(results=results, hit_rate=hit_rate)

    # ── Faithfulness evaluation ────────────────────────────────────────────────

    def evaluate_faithfulness(
        self,
        pairs: list[QAPair],
        answers: list[str],
    ) -> FaithfulnessReport:
        """
        Measure answer faithfulness across all test pairs.

        For each (pair, answer), splits expected_answer into key phrases
        and checks how many appear (case-insensitive) in the generated answer.

        Score = matched_phrases / total_phrases per question.
        mean_score = average across all questions.

        Args:
            pairs:   List of QAPair objects.
            answers: Generated answers in the same order as pairs.

        Returns:
            FaithfulnessReport with per-question scores and mean_score.

        Raises:
            ValueError: If len(pairs) != len(answers).
        """
        if len(pairs) != len(answers):
            raise ValueError(
                f"pairs ({len(pairs)}) and answers ({len(answers)}) must have the same length"
            )

        if not pairs:
            return FaithfulnessReport(results=[], mean_score=0.0)

        results: list[FaithfulnessResult] = []

        for pair, answer in zip(pairs, answers, strict=True):
            phrases = _split_phrases(pair.expected_answer)
            answer_lower = answer.lower()

            matched: list[str] = []
            missing: list[str] = []

            for phrase in phrases:
                if phrase.lower() in answer_lower:
                    matched.append(phrase)
                else:
                    missing.append(phrase)

            score = len(matched) / len(phrases) if phrases else 0.0

            results.append(
                FaithfulnessResult(
                    question=pair.question,
                    expected_answer=pair.expected_answer,
                    generated_answer=answer,
                    score=score,
                    matched_phrases=matched,
                    missing_phrases=missing,
                )
            )

            logger.debug(
                "Faithfulness [%s]: score=%.2f matched=%s missing=%s",
                pair.id,
                score,
                matched,
                missing,
            )

        mean_score = sum(r.score for r in results) / len(results)

        logger.info(
            "Faithfulness eval complete: mean_score=%.1f%%",
            mean_score * 100,
        )
        return FaithfulnessReport(results=results, mean_score=mean_score)
