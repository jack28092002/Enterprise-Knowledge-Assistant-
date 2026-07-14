# Plan: M4 — Generation & Citations

## No new dependencies needed
Ollama is already running locally. We call it over HTTP with `httpx`,
which is already installed (it's a FastAPI test dependency).

## New files

### `src/eka/generation/base.py` — LLMProvider ABC
```python
class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str: ...
```
Same pattern as EmbeddingProvider — open/closed, swappable.

### `src/eka/generation/prompt.py` — Prompt builder
```python
def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str: ...
```
Pure function — no LLM, no external deps. Takes the question and chunks,
returns a fully-formed prompt string. Independently testable.

Prompt structure:
```
You are a helpful assistant. Answer the question using ONLY the context
provided below. If the answer is not in the context, say so clearly.
Cite the source number [1], [2], etc. when you use information from it.

Context:
[1] Source: policy.pdf | Page: 2 | Score: 0.92
---
<chunk text>
---

[2] Source: manual.pdf | Page: 0 | Score: 0.85
---
<chunk text>
---

Question: <user question>

Answer:
```

### `src/eka/generation/ollama.py` — Ollama LLM provider
```python
class OllamaProvider(LLMProvider):
    def __init__(self, model: str, base_url: str, timeout: int): ...
    def generate(self, prompt: str) -> str: ...
```
Uses `httpx.post()` to call Ollama's `/api/generate` endpoint.
Returns the concatenated response text.
Raises `LLMError` (custom exception) if Ollama is unreachable or returns
a non-200 status — lets the route handler return a clean HTTP 500.

### `src/eka/generation/generator.py` — AnswerGenerator
```python
@dataclass
class AnswerResult:
    answer: str
    sources: list[RetrievedChunk]

class AnswerGenerator:
    def __init__(self, llm: LLMProvider): ...
    def generate(self, question: str, chunks: list[RetrievedChunk]) -> AnswerResult: ...
```
Thin orchestrator: build_prompt → llm.generate → AnswerResult.
No logic beyond wiring — keeps each piece independently testable.

## Modified files

### `src/eka/api/routes.py`
- `build_generator()` factory at module level (patchable in tests)
- `query_documents()` now calls retriever → generator → returns real answer
- `QueryResponse.answer` is the LLM output, not the M3 stub string

### `src/eka/config.py`
- `llm_timeout: int = 120` — Ollama can be slow; configurable via env var

## Implementation Order (TDD)
1. Write all failing tests (test_prompt.py, test_generator.py, test_m4_query.py)
2. Implement base.py (ABC — trivial)
3. Implement prompt.py → unit tests green
4. Implement ollama.py (mocked in unit tests, real in @slow)
5. Implement generator.py → unit tests green
6. Wire routes.py → integration tests green
7. Full suite green

## Key Technical Decisions

**Why httpx not requests for Ollama?**
httpx is already installed (FastAPI test dep). It supports both sync and async,
and its interface is identical to requests for our use case. Zero new deps.

**Why a custom LLMError instead of letting httpx exceptions bubble?**
The route handler should return HTTP 500 with a clean message when the LLM
is unavailable. If we let `httpx.ConnectError` bubble, FastAPI returns a 500
with a raw Python traceback as the body — not user-friendly. Catching at the
provider level and re-raising `LLMError` gives us one predictable exception
type to handle in the route.

**Why keep prompt construction as a pure function?**
A pure function is the easiest thing to test — no mock needed, no side
effects. You pass in chunks, you get a string out. Any change to the prompt
structure is immediately visible in the test output. This is the highest-value
test in the whole codebase: it verifies exactly what the LLM will see.

**Why AnswerResult carries the full chunks, not just filenames?**
The route handler formats SourceReference from RetrievedChunk. Passing the
full chunks means the route can access score, page, content — it doesn't need
to re-fetch anything. Simpler data flow.

**Interview talking point:**
"The prompt template is the most important piece of a RAG system. I kept it
as a pure function so I could test exactly what the LLM receives. Getting the
context injection format wrong is the number-one cause of hallucination in RAG —
the LLM ignores the context if the prompt structure is confusing."
