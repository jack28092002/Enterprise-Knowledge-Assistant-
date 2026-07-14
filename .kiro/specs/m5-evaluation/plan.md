# Plan: M5 — Evaluation

## No new dependencies needed
All scoring logic uses plain Python string operations.
The CLI uses stdlib `argparse` and `json`. Zero new packages.

## New files

### `src/eka/evaluation/models.py` — Report dataclasses
```python
@dataclass class RetrievalResult  # one question's retrieval outcome
@dataclass class RetrievalReport  # aggregate over all pairs
@dataclass class FaithfulnessResult  # one question's faithfulness outcome
@dataclass class FaithfulnessReport  # aggregate over all pairs
```
Plain dataclasses — no deps, importable anywhere.

### `src/eka/evaluation/evaluator.py` — Evaluator class
```python
class Evaluator:
    def __init__(self, retriever: Retriever): ...
    def evaluate_retrieval(self, pairs: list[QAPair]) -> RetrievalReport: ...
    def evaluate_faithfulness(
        self, pairs: list[QAPair], answers: list[str]
    ) -> FaithfulnessReport: ...
```

**Retrieval scoring logic:**
For each pair, call `retriever.search(question, top_k)` and check if
`expected_source` appears in any of the returned `RetrievedChunk.source`
fields. Binary hit/miss per question.

**Faithfulness scoring logic:**
Split `expected_answer` into key phrases (split on `,` and `;`).
For each phrase, check if it appears (case-insensitive) in `generated_answer`.
Score = matching_phrases / total_phrases. No LLM needed.

### `src/eka/evaluation/run.py` — CLI entry point
```python
# uv run python -m eka.evaluation.run [--qa-file PATH] [--top-k N]
```
- Loads `evaluation/test_qa_pairs.json`
- Builds retriever from settings (same as API)
- Runs retrieval eval → prints RetrievalReport
- Optionally runs faithfulness eval if `--with-llm` flag is passed
  (calls the real Ollama pipeline for each question)
- Exits 0 always (eval is informational, not a hard gate)

### `evaluation/test_qa_pairs.json` — Updated with real content
Replace the placeholder with 5 realistic Q&A pairs based on sample
documents we'll add to `data/raw/sample.md`.

## Modified files

### `data/raw/sample.md` — Sample corpus
A realistic 500-word document covering:
- Return/refund policy
- Enterprise license terms
- Support contact info
- Password reset procedure
- Data retention policy

This gives the eval meaningful content to retrieve from.

## Implementation Order (TDD)
1. Write models.py (dataclasses — no tests needed)
2. Write sample.md corpus + test_qa_pairs.json
3. Write failing tests for Evaluator
4. Implement Evaluator → tests green
5. Write run.py CLI
6. Manual smoke test: run the CLI

## Key Technical Decisions

**Why hand-written rubric over RAGAS?**
RAGAS calls a second LLM (GPT-4) to judge answers — that adds cost and a
network dependency. For a 5-10 pair eval set, a keyword rubric is more
transparent and just as useful for catching regressions. In the interview:
"I'd upgrade to RAGAS in production where we have 1000+ test pairs and need
semantic judgment, not just keyword matching."

**Why expected_answer as key phrases (not full text)?**
LLM answers are non-deterministic — the exact wording changes every run.
Checking for key factual phrases ("30 days", "online portal") is reproducible
and tells you whether the LLM used the right information, regardless of phrasing.

**Why retrieval eval without LLM?**
Retrieval hit rate is the single most important metric in RAG — if the right
chunks aren't retrieved, no amount of LLM quality helps. Running it without
the LLM makes it fast (~1s) and suitable for running on every code change.

**Interview talking point:**
"I separated retrieval evaluation from generation evaluation. Retrieval runs
in ~1 second with no LLM. If hit rate drops after a config change, I know
the problem is in the embedding or chunking layer before even calling the LLM.
That isolation is worth more than a combined RAGAS score for debugging."
