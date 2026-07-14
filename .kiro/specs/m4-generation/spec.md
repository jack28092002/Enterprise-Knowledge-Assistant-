# Spec: M4 — Generation & Citations

## What is this milestone?
M4 adds the final RAG step: take the retrieved chunks from M3, build a
prompt that injects them as context, call the LLM, and return a grounded
answer with source citations. After M4, `POST /query` is fully end-to-end.

## Plain-English Explanation of Key Concepts

**What is prompt construction in RAG?**
The LLM doesn't know your documents. We have to tell it the relevant content
*in the prompt itself*. We take the top-K retrieved chunks, format them as
numbered context blocks, and instruct the LLM to answer *only from that
context*. This is what makes the answer "grounded" — it's based on evidence
we injected, not the LLM's training memory.

**What is citation attribution?**
Each context block is labelled with its source (e.g. `[1] policy.pdf p.2`).
The LLM is instructed to reference these labels in its answer. We then parse
those labels out to build the `sources` list in the response — so the user
can trace every claim back to the exact document and page.

**What is Ollama?**
Ollama runs open-source LLMs (like llama3.2) locally on your machine, for
free, with no API key. It exposes an OpenAI-compatible REST API at
`http://localhost:11434`. We call it directly over HTTP with `httpx`.

---

## User Stories

- US-01: As a user, I want `POST /query` to return a natural-language answer
  grounded in my documents, not a placeholder message.
- US-02: As a user, I want the answer to include source citations so I can
  verify which document and page each claim came from.
- US-03: As a developer, I want the LLM provider to be swappable via a config
  variable — Ollama locally, Bedrock in production — without code changes.
- US-04: As a developer, I want the prompt template to be independently testable
  so I can verify context injection without calling a real LLM.

---

## Acceptance Criteria

| # | Criterion | How to verify |
|---|---|---|
| AC-01 | `build_prompt(question, chunks)` returns a string containing the question and all chunk content | Unit test: inspect output string |
| AC-02 | Each chunk appears as a numbered citation block `[1]`, `[2]`, … in the prompt | Unit test: assert `[1]` in prompt |
| AC-03 | `OllamaProvider.generate(prompt)` returns a non-empty string | Integration test with real Ollama (marked @slow) |
| AC-04 | `OllamaProvider` implements the `LLMProvider` ABC | isinstance check |
| AC-05 | `AnswerGenerator.generate(question, chunks)` returns an `AnswerResult` with `answer` and `sources` fields | Unit test with mocked OllamaProvider |
| AC-06 | Sources in `AnswerResult` match the chunks passed in | Unit test: assert source filenames match |
| AC-07 | `POST /query` returns HTTP 200 with a real `answer` string (not the M3 stub) | Integration test via TestClient with mocked LLM |
| AC-08 | `POST /query` response `sources` list reflects the retrieved chunks | Integration test |
| AC-09 | All M0–M3 tests still pass | `uv run pytest -m "not slow"` exits 0 |

---

## Data Structures

```python
@dataclass
class AnswerResult:
    answer:  str                     # LLM-generated answer text
    sources: list[RetrievedChunk]    # chunks used to generate the answer
```

---

## Out of Scope for M4
- No streaming responses (single-shot generate only)
- No conversation history / multi-turn chat
- No answer caching
- No AWS Bedrock LLM (M6)
- No RAG evaluation scoring (M5)
