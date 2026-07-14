# Interview Q&A Prep Sheet
## Enterprise Knowledge Assistant — RAG Pipeline

This document prepares you for every technical question an interviewer
can ask about this project. Each answer is written to be spoken aloud —
not read. Practice until each answer flows naturally in 60–90 seconds.

---

## 1. "Walk me through this project" (STAR format, ~2 minutes)

**Situation:**
"Internal documents — policy manuals, product guides — sit in PDFs that
employees never fully read. Standard LLMs can't help because they don't
know your private documents, and they hallucinate when forced to guess."

**Task:**
"I needed to build a RAG pipeline that ingests private documents, finds
the most relevant content for any question, and generates a grounded answer
with citations — so every claim can be traced back to a specific page."

**Action:**
"I followed Spec-Driven Development — wrote a spec before any code, then
broke it into milestones. The pipeline has five layers:

1. **Ingestion** — PDF and Markdown files are loaded, split into 512-char
   chunks with 50-char overlap using LangChain's RecursiveCharacterTextSplitter.
2. **Embedding** — each chunk is converted to a 384-dimensional vector using
   HuggingFace's `all-MiniLM-L6-v2`, running locally for free.
3. **Vector Storage** — chunks and vectors are persisted to LanceDB with
   deterministic IDs, making re-ingestion idempotent.
4. **Retrieval** — a user question is embedded with the same model, then
   LanceDB cosine similarity search returns the top-K most relevant chunks.
5. **Generation** — the retrieved chunks are injected into a numbered prompt,
   and Ollama (llama3.2:3b, local, free) generates a grounded answer.

I exposed everything through a FastAPI REST API and added a custom evaluation
layer that measures retrieval hit rate and answer faithfulness against 8
ground-truth Q&A pairs — without needing an external judge model."

**Result:**
"The pipeline is fully end-to-end: `POST /ingest`, then `POST /query` returns
a cited answer in under 20 seconds on a laptop CPU. The evaluation script shows
hit rate and faithfulness scores in about 1 second for retrieval-only mode.
147 tests, 90%+ coverage, ruff/black/mypy all clean."

---

## 2. Tech Stack — Why These Choices?

### Why LangChain over LlamaIndex?
"Both are good. I chose LangChain because it has more interview recognition
and better community documentation for RAG-specific patterns like
RecursiveCharacterTextSplitter. LlamaIndex is stronger for complex nested
index structures, which I didn't need here. Either would work — the choice
was about familiarity-to-interview-ratio."

### Why LanceDB over ChromaDB or Pinecone?
"ChromaDB was the original plan, but it requires Microsoft C++ Build Tools
to compile `chroma-hnswlib` from source on Windows with Python 3.14 — which
isn't installed here. FAISS has the same issue. LanceDB ships pre-built wheels
for Python 3.14 on Windows. I documented this in ADR-004.

The more important point: I built a `VectorStore` abstraction so swapping the
backend is a one-class change. If I needed Pinecone in production I'd write
`PineconeVectorStore` and change one environment variable."

### Why Ollama over OpenAI API?
"Zero cost, zero API key, runs offline. For a demo/interview project that's
the right call. The `OllamaProvider` implements the same `LLMProvider` ABC as
a future `BedrockProvider` would. The prompt, retriever, and generator never
import Ollama directly — they depend on the interface."

### Why `all-MiniLM-L6-v2`?
"It sits in the quality/speed sweet spot for a local demo: 384 dimensions,
~90MB download, runs on CPU, well-benchmarked on semantic similarity tasks.
The 256-token optimal input range aligns with my 512-char chunk size (≈128
tokens). Swapping to `text-embedding-3-small` or Bedrock Titan is a one-class
change via `EmbeddingProvider`."

### Why FastAPI?
"It plays to my web development background — I've shipped REST APIs before
so this wasn't a new learning curve. It gives automatic OpenAPI docs at
`/docs`, native Pydantic validation, and async support. It's also the
standard choice for production AI inference services."

### Why `uv` over pip/poetry?
"uv is 10–100x faster than pip and produces a deterministic lockfile.
It's the modern Python standard as of 2025. `uv sync` installs the full
environment in under 10 seconds from a clean checkout."

---

## 3. Deep Dives — Chunking

### "Why 512 characters and 50 overlap?"
"The `all-MiniLM-L6-v2` model has an optimal input range of ~256 tokens.
At roughly 4 characters per token, 512 characters ≈ 128 tokens — well within
that range. Too small (say, 100 chars) and chunks lose surrounding context;
too large (say, 2000 chars) and the retrieved chunk is noisy, pushing
irrelevant text into the prompt.

The 50-character overlap prevents a sentence from being cut in half at a
boundary — the key phrase near the end of one chunk also appears at the start
of the next, so it's never lost. Both values are environment variable
configurable; I'd tune them with retrieval hit rate metrics if I had more data."

### "Why RecursiveCharacterTextSplitter over simple fixed-size splitting?"
"Fixed-size splitting lands at an arbitrary character position — mid-sentence,
mid-word. RecursiveCharacterTextSplitter tries natural boundaries in order:
paragraph break → line break → sentence end → space → character. So it only
cuts mid-word as a last resort. The result is semantically coherent chunks
rather than randomly truncated text. This directly improves retrieval quality
because embedding models perform better on complete sentences."

---

## 4. Deep Dives — Embedding and Retrieval

### "How does similarity search actually work here?"
"During ingestion, every chunk is converted to a 384-dimensional float vector
by the embedding model. These vectors capture semantic meaning — 'return policy'
and 'how do I get a refund' produce similar vectors even with no shared words.

At query time, the question goes through the same model to get a query vector.
LanceDB then computes the cosine distance between the query vector and every
stored chunk vector, and returns the K closest ones — the most semantically
similar chunks to the question.

I convert LanceDB's distance (0 = identical, up to 2 = opposite) to a score
(1 − distance) so the API exposes an intuitive 0–1 relevance score."

### "Why cosine similarity over dot product or L2?"
"Cosine similarity measures the angle between vectors, not their magnitude.
That makes it robust to chunks of different lengths — a short one-sentence
chunk and a long paragraph on the same topic will score similarly. L2
distance penalises longer vectors regardless of topic similarity, which
would bias retrieval towards shorter chunks."

### "What's the top_k tradeoff?"
"Fewer chunks (top_k=2) means a tighter, more focused prompt — good for
precise factual questions. More chunks (top_k=6) gives the LLM more context
— better for questions that span multiple sections. I default to 4, which is
the industry standard starting point. I'd tune it using retrieval hit rate:
increase top_k until hit rate plateaus, then stop."

---

## 5. Deep Dives — Generation and Citations

### "How does the prompt prevent hallucination?"
"Three mechanisms:

1. The grounding instruction says 'Answer using ONLY the context below' —
   explicitly forbidding the LLM from using prior knowledge.
2. Each context block is labelled [1], [2], [3] with source/page/score.
   The LLM is told to cite these labels, creating an evidence trail.
3. An explicit fallback phrase: 'If the answer is not in the context, say:
   I could not find an answer in the provided documents.' This gives the LLM
   a safe exit instead of guessing.

None of these eliminate hallucination entirely — nothing does. But they
significantly reduce it. The evaluation layer catches regressions."

### "How would you detect hallucination at scale?"
"Three approaches I'd layer:

1. **Faithfulness scoring** (what I built): check that the answer's key claims
   appear in the retrieved chunks. Fast, no second LLM needed.
2. **LLM-as-judge** (RAGAS-style): use a second, stronger model (GPT-4) to
   score whether the answer is supported by the context. More accurate but
   adds cost and latency.
3. **Source consistency check**: verify that any citation [N] the LLM references
   actually exists in the prompt context. Pure string matching, free, catches
   citation fabrication."

### "Why a pure function for build_prompt()?"
"A pure function has no side effects and always produces the same output for
the same input. That makes it trivially testable — no mocks, no fixtures, just
call it and assert on the string. The prompt template is the most critical piece
of a RAG system. Any change to the format is immediately caught by unit tests
in CI, before it ever reaches a demo."

---

## 6. Deep Dives — Evaluation

### "Why not use RAGAS?"
"RAGAS calls a second LLM (usually GPT-4) to judge faithfulness. That adds
API cost, network latency, and a non-deterministic judge into the eval loop.
For a 5–10 pair eval set with a clear keyword rubric, I can explain every
scoring decision in the interview and reproduce results offline.

The tradeoff is that keyword matching misses paraphrases — 'thirty days'
won't match '30 days'. In production with 1000+ test pairs, I'd upgrade to
RAGAS for semantic evaluation. The interface stays the same; only the
`evaluate_faithfulness()` implementation changes."

### "Why separate retrieval eval from faithfulness eval?"
"Retrieval eval has no LLM dependency — it runs in ~1 second. If my hit rate
drops after changing chunk size, I know the problem is in the embedding or
chunking layer before I've spent 2 minutes waiting for LLM responses. That
isolation is worth more than a single combined score for debugging. It also
means I can run retrieval eval on every code change in CI without a cost."

---

## 7. Deep Dives — Scaling

### "How would you scale this to millions of documents?"
"Current architecture is single-process, single-machine. The changes I'd make:

1. **Vector store**: swap `LanceDB` for a managed service like Pinecone,
   Weaviate, or pgvector. The `VectorStore` interface isolates this change.
2. **Ingestion**: move to async workers (Celery or AWS Lambda) that process
   documents in parallel. The `IngestionPipeline.run()` method is already
   stateless — it takes a directory and returns chunks. Just run it in N
   workers pointing at N document batches.
3. **Embedding**: batch documents across GPU workers. The `EmbeddingProvider`
   interface is already batch-aware — `embed(texts: list[str])` accepts any
   number of texts.
4. **LLM**: swap Ollama for AWS Bedrock or a hosted endpoint. One class change.
5. **API**: add a queue (SQS or Redis) in front of `/ingest` for large
   ingestion jobs so the HTTP request returns immediately."

### "How would you handle document updates?"
"Re-run `/ingest`. The upsert logic uses deterministic IDs (`{source}_{page}_{chunk_index}`)
so re-ingesting a changed document overwrites the old chunks without creating
duplicates. For deleted documents, I'd add a `--reset-source` flag to
`VectorStore` that drops all chunks from a specific source before re-indexing.
This is a one-method addition — the interface is already designed for it."

---

## 8. Career Pivot Framing

### "Why RAG specifically?"
"RAG sits exactly at the intersection of my skills. The data pipeline
(load, chunk, embed, store) is a classic ETL problem — I've built pipelines
before. The API layer is a REST service — familiar ground from my web dev
internship. The LLM integration is the new piece, but RAG is the most
grounded form of LLM engineering: the system's quality is measurable,
its failures are debuggable, and every answer is traceable to source material.

That traceability is what makes RAG suited for enterprise use. You can't
deploy a black-box LLM to answer HR policy questions — you need citations.
RAG solves that."

### "How did your web dev background help?"
"Significantly. FastAPI's dependency injection pattern, Pydantic's validation
model, HTTP status codes, JSON request/response schemas — all of that was
muscle memory. I spent zero time learning the API layer and used that time
on the AI components instead.

More importantly, I brought software engineering habits that pure ML engineers
often skip: clean interfaces, TDD, conventional commits, pre-commit hooks, ADRs.
The codebase has 147 tests, 90%+ coverage, and ruff/mypy clean — that's unusual
for a personal AI project and it's a direct result of my engineering background."

### "What would you do differently with more time?"
"Three things:

1. **Streaming responses**: Ollama supports streaming. The current `OllamaProvider`
   waits for the full response. A streaming endpoint would improve perceived
   latency significantly.
2. **Hybrid retrieval**: add BM25 keyword search alongside the vector search and
   combine scores. This improves recall for exact-match queries (product codes,
   specific dates) where semantic search underperforms.
3. **AWS Bedrock provider**: the interface is already defined in M6. It's a
   one-class implementation to demonstrate cloud readiness."

---

## 9. Resume Talking Points

Use this to bridge your unchanged resume to this project.

**Web dev internship → FastAPI layer:**
"My internship gave me Python REST API experience. I applied that directly to
the FastAPI layer here — request validation, error handling, HTTP status codes,
OpenAPI documentation. The /ingest and /query endpoints follow the same
patterns I used in the internship, just serving ML pipeline calls instead of
database queries."

**Python/JS background → tooling choices:**
"My Python background meant I could set up the project with production-grade
tooling from day one: `uv` for package management, `ruff`/`black`/`mypy` for
code quality, `pre-commit` hooks, conventional commits. These are the habits
that separate a portfolio project from a production codebase."

**GATE preparation → theory foundation:**
"My GATE preparation year built deep ML fundamentals — I understand
transformer attention, why cosine similarity works for semantic search, and
what makes RAG architecturally different from a fine-tuned model. That theory
is what let me pass Round 1. This project proves I can translate it into working
code with real software engineering rigour."

**One-line summary:**
"I used my web dev background to build the API and tooling layer fast, my ML
theory to design the RAG architecture correctly, and my engineering habits to
make it interview-ready — clean, tested, documented, and fully end-to-end."

---

## 10. Quick-Fire Answers

| Question | 15-second answer |
|---|---|
| What is RAG? | "Retrieval-Augmented Generation — find relevant document chunks, inject them into the prompt, generate a grounded answer. No fine-tuning, no hallucination of private data." |
| What is an embedding? | "A list of numbers representing the meaning of a piece of text. Similar meanings produce similar numbers. That's what makes semantic search work." |
| What is a vector store? | "A database optimised for similarity search over embedding vectors. Like a SQL database but the query is 'find me the 4 rows most similar to this vector'." |
| What is chunking? | "Splitting documents into pieces small enough to fit in a prompt, while keeping each piece semantically coherent. Size and overlap are the key parameters to tune." |
| What is top_k? | "How many chunks to retrieve and inject into the prompt. More = more context for the LLM. Fewer = tighter, less noisy prompt. Default is 4." |
| Why not just use ChatGPT? | "ChatGPT doesn't know your private documents. RAG injects your documents into the context at query time — no fine-tuning, no data sharing with OpenAI." |
| How do you know the answer is correct? | "Citation attribution: every answer references numbered context blocks [1][2]. Evaluation: retrieval hit rate and faithfulness scoring against ground-truth pairs." |
| What would break at 1M documents? | "LanceDB's flat cosine scan becomes slow. Switch to a managed vector DB (Pinecone/Weaviate) with an ANN index. One-class change behind the VectorStore interface." |
