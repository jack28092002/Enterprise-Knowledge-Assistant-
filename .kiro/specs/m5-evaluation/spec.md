# Spec: M5 — Evaluation

## What is this milestone?
M5 adds a lightweight RAG evaluation layer: a small set of hand-written
ground-truth Q&A pairs, a scoring rubric, and a CLI script that runs the
full pipeline against those pairs and reports scores.

After M5, you can run `uv run python -m eka.evaluation.run` and get a
clear report showing how well the RAG system is working — before the
interview, and whenever you change a config parameter.

## Plain-English Explanation of Key Concepts

**Why evaluate RAG separately from the LLM?**
RAG has two independently-failing components:
1. Retrieval — did we fetch the right chunks?
2. Generation — did the LLM answer faithfully from what was retrieved?

If the answer is wrong, you need to know *where* the fault is. Evaluating
both stages separately makes debugging much faster.

**What is Retrieval Hit Rate?**
For each test question, we check whether the expected answer's source
document appears in the top-K retrieved chunks. If it does — that's a hit.
Hit rate = hits / total questions. This tells you if the embedding + search
is working without needing an LLM at all.

**What is Faithfulness Score?**
For each test question, after generating an answer, we check how many of
the expected answer's key phrases appear in the generated answer. This is a
lightweight proxy for "did the LLM use the context?" — no external judge
model required.

**Why not use RAGAS?**
RAGAS is a full evaluation framework that calls a second LLM (usually GPT-4)
to judge faithfulness. It adds cost, latency, and a dependency. For an
interview project, a small custom rubric with 5–10 hand-written test pairs
is more defensible — you understand every line of it and can explain the
scoring logic clearly.

---

## User Stories

- US-01: As a developer, I want to run a single command and see retrieval
  hit rate and faithfulness scores so I can tell if the pipeline is working.
- US-02: As a developer, I want the eval to run against a fixed set of
  ground-truth Q&A pairs so results are reproducible.
- US-03: As a developer, I want each test result (pass/fail, score, details)
  printed clearly so I can debug failures quickly.
- US-04: As a developer, I want the evaluator to work without a running LLM
  for retrieval-only evaluation (faithfulness is LLM-optional).

---

## Acceptance Criteria

| # | Criterion | How to verify |
|---|---|---|
| AC-01 | `Evaluator.evaluate_retrieval(pairs)` returns a `RetrievalReport` with hit_rate in [0,1] | Unit test with mocked retriever |
| AC-02 | A hit is recorded when expected_source appears in retrieved chunk sources | Unit test: seed store with matching source |
| AC-03 | `Evaluator.evaluate_faithfulness(pairs, answers)` returns a `FaithfulnessReport` with mean_score in [0,1] | Unit test with known expected phrases |
| AC-04 | Faithfulness score for a perfect answer (contains all key phrases) is 1.0 | Unit test |
| AC-05 | Faithfulness score for an empty answer is 0.0 | Unit test |
| AC-06 | `evaluation/test_qa_pairs.json` has at least 5 Q&A pairs with question, expected_answer, expected_source | Check file exists and is valid JSON |
| AC-07 | `uv run python -m eka.evaluation.run` prints a report and exits 0 | Run the command |
| AC-08 | All M0–M4 tests still pass | `uv run pytest -m "not slow"` exits 0 |

---

## Data Structure

```python
# One test case in evaluation/test_qa_pairs.json
{
  "question": "What is the return policy?",
  "expected_answer": "30 days",          # key phrase(s) that must appear in answer
  "expected_source": "policy.md"         # source file that must appear in retrieved chunks
}

# Report dataclasses
@dataclass
class RetrievalResult:
    question: str
    hit: bool                # expected_source found in top-K chunks?
    retrieved_sources: list[str]

@dataclass
class RetrievalReport:
    results: list[RetrievalResult]
    hit_rate: float          # hits / total

@dataclass
class FaithfulnessResult:
    question: str
    expected_answer: str
    generated_answer: str
    score: float             # fraction of key phrases found in answer

@dataclass
class FaithfulnessReport:
    results: list[FaithfulnessResult]
    mean_score: float
```

---

## Out of Scope for M5
- No LLM-as-judge evaluation (requires GPT-4 / second model)
- No RAGAS integration
- No CI enforcement of score thresholds (mention in interview as next step)
- No streaming eval progress
