"""
Data models for the RAG evaluation layer.

Plain dataclasses — no external dependencies.
Importable by the evaluator, CLI, and any future dashboard without
pulling in LanceDB, embedders, or LLM providers.
"""

from dataclasses import dataclass, field

# ── Input ──────────────────────────────────────────────────────────────────────


@dataclass
class QAPair:
    """
    A single ground-truth question-answer pair used for evaluation.

    Loaded from evaluation/test_qa_pairs.json.

    Attributes:
        id:              Human-readable identifier (e.g. 'qa-01').
        question:        The natural-language question to ask the pipeline.
        expected_answer: Key phrase(s) that must appear in a correct answer.
                         Comma/semicolon-separated for multi-phrase checks.
                         Example: "30 days" or "30 days, online portal"
        expected_source: Filename of the document that should be retrieved.
                         Example: "sample.md"
        notes:           Optional explanation of what this pair tests.
    """

    id: str
    question: str
    expected_answer: str
    expected_source: str
    notes: str = ""


# ── Retrieval evaluation ───────────────────────────────────────────────────────


@dataclass
class RetrievalResult:
    """
    The retrieval outcome for a single QAPair.

    Attributes:
        question:          The question asked.
        hit:               True if expected_source appeared in retrieved chunks.
        retrieved_sources: List of source filenames actually retrieved.
        expected_source:   The source we were looking for.
    """

    question: str
    hit: bool
    retrieved_sources: list[str]
    expected_source: str


@dataclass
class RetrievalReport:
    """
    Aggregate retrieval evaluation result over all QAPairs.

    Attributes:
        results:  Per-question results.
        hit_rate: Fraction of questions where the expected source was retrieved.
                  Range [0.0, 1.0]. 1.0 = perfect retrieval.
    """

    results: list[RetrievalResult] = field(default_factory=list)
    hit_rate: float = 0.0

    def summary(self) -> str:
        """Human-readable one-line summary."""
        hits = sum(1 for r in self.results if r.hit)
        total = len(self.results)
        return (
            f"Retrieval Hit Rate: {self.hit_rate:.1%}  "
            f"({hits}/{total} questions retrieved the expected source)"
        )


# ── Faithfulness evaluation ────────────────────────────────────────────────────


@dataclass
class FaithfulnessResult:
    """
    The faithfulness outcome for a single QAPair.

    Faithfulness measures whether the generated answer contains the
    expected key phrases from the ground-truth answer. It is a lightweight
    proxy for "did the LLM use the retrieved context correctly?"

    Attributes:
        question:         The question asked.
        expected_answer:  The key phrase(s) we expected in the answer.
        generated_answer: The LLM's actual answer.
        score:            Fraction of expected key phrases found in the answer.
                          Range [0.0, 1.0]. 1.0 = all key phrases present.
        matched_phrases:  Which phrases were found.
        missing_phrases:  Which phrases were not found.
    """

    question: str
    expected_answer: str
    generated_answer: str
    score: float
    matched_phrases: list[str] = field(default_factory=list)
    missing_phrases: list[str] = field(default_factory=list)


@dataclass
class FaithfulnessReport:
    """
    Aggregate faithfulness evaluation result over all QAPairs.

    Attributes:
        results:    Per-question results.
        mean_score: Average faithfulness score across all questions.
                    Range [0.0, 1.0]. 1.0 = all expected phrases found in all answers.
    """

    results: list[FaithfulnessResult] = field(default_factory=list)
    mean_score: float = 0.0

    def summary(self) -> str:
        """Human-readable one-line summary."""
        perfect = sum(1 for r in self.results if r.score == 1.0)
        total = len(self.results)
        return (
            f"Faithfulness Score:  {self.mean_score:.1%}  "
            f"({perfect}/{total} questions answered with all key phrases)"
        )
