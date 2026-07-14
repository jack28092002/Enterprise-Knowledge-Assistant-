# Spec: M3 — Retrieval

## What is this milestone?
M3 adds the search layer: given a user's natural-language question, embed it
with the same model used during ingestion, search LanceDB for the top-K most
semantically similar chunks, and return them with source metadata.

After M3, `POST /query` returns real retrieved chunks instead of a stub.
The LLM answer generation layer (M4) will consume these chunks to produce
a grounded answer — M3 is the "fetch the evidence" step.

## Plain-English Explanation of Key Concepts

**What is similarity search?**
Every chunk stored in M2 has a 384-dim vector representing its meaning.
When a query arrives, we embed it the same way (same model, same 384 dims).
LanceDB then computes the distance between the query vector and every stored
chunk vector, and returns the K closest ones — the chunks most semantically
similar to the question, even if they share no exact words with it.

**What distance metric?**
We use cosine similarity (the angle between two vectors). A score of 1.0 means
identical meaning; 0.0 means completely unrelated. LanceDB exposes this as
`_distance` in the result (lower = more similar for L2; for cosine, LanceDB
returns 1 - cosine_similarity, so lower is still better).

**What is top-K?**
We only inject K chunks into the prompt (default K=4 from `retrieval_top_k`).
Injecting too many chunks makes the prompt noisy and pushes relevant content
out of the LLM's attention window. 4 is a standard starting value.

---

## User Stories

- US-01: As a developer, I want `POST /query` to return the top-K most relevant
  chunks for a question so the generation layer (M4) can use them.
- US-02: As a developer, I want each retrieved chunk to carry its source filename,
  page number, chunk index, and relevance score so citations work in M4.
- US-03: As a developer, I want a clear error when queried before any documents
  have been ingested (empty vector store).
- US-04: As a developer, I want retrieval_top_k configurable via environment
  variable without code changes.

---

## Acceptance Criteria

| # | Criterion | How to verify |
|---|---|---|
| AC-01 | `Retriever.search(query, top_k)` returns a list of `RetrievedChunk` objects | Unit test with seeded vector store |
| AC-02 | The most semantically similar chunk ranks first in results | Integration test: seed store with known chunks, verify top result |
| AC-03 | `RetrievedChunk` has `content`, `source`, `page`, `chunk_index`, `score` fields | Inspect dataclass fields |
| AC-04 | `top_k` is respected — never more than K results returned | Unit test: request K=2, assert len == 2 |
| AC-05 | Querying an empty vector store returns `[]`, not an exception | Unit test |
| AC-06 | `POST /query` returns HTTP 200 with `sources` list populated from retrieved chunks | Integration test via TestClient |
| AC-07 | `POST /query` with empty question returns HTTP 422 (Pydantic validation) | Test: send `{"question": ""}` |
| AC-08 | `POST /query` with question > 2000 chars returns HTTP 422 | Test: send oversized payload |
| AC-09 | All existing M0–M2 tests still pass | `uv run pytest -m "not slow"` exits 0 |

---

## Data Structure

```python
@dataclass
class RetrievedChunk:
    content: str        # the chunk text
    source:  str        # source filename e.g. "policy.pdf"
    page:    int        # 0-indexed page number
    chunk_index: int    # position within the document
    score:  float       # similarity score (0–1, higher = more relevant)
```

---

## Out of Scope for M3
- No LLM answer generation (M4)
- No prompt construction (M4)
- No hybrid BM25 + vector retrieval (mentioned in Phase 0 as optional)
- No re-ranking layer
