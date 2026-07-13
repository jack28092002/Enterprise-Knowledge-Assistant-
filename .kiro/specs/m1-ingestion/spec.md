# Spec: M1 — Ingestion & Chunking

## What is this milestone?
M1 builds the first real piece of the RAG pipeline: the ability to read documents
(PDF and Markdown) off disk, split them into chunks, and return those chunks with
full source metadata attached. No embedding or vector store yet — that is M2.
The output of M1 is a list of `DocumentChunk` objects ready to be embedded.

## Plain-English Explanation of Key Concepts

**Why chunk at all?**
LLMs have a context window limit — you cannot feed a 200-page PDF into a prompt.
Chunking breaks documents into pieces small enough to fit in a prompt, while keeping
each piece semantically meaningful.

**What is chunk size and overlap?**
- `chunk_size`: the maximum number of characters per chunk (we use 512 as the default).
  Too small → chunks lose context. Too large → prompt gets noisy, retrieval quality drops.
- `chunk_overlap`: how many characters the end of one chunk shares with the start of
  the next (default 50). Overlap prevents a sentence from being cut in half at a
  boundary, losing meaning across chunks.

**What is RecursiveCharacterTextSplitter?**
LangChain's splitter that tries to split on natural boundaries first:
paragraph breaks → sentence breaks → word breaks → character breaks.
This produces more semantically coherent chunks than naive fixed-size splitting.

---

## User Stories

- US-01: As a developer, I want to call `POST /ingest` and have all PDF and markdown
  files in `data/raw/` loaded and chunked, so the vector store can be populated in M2.
- US-02: As a developer, I want each chunk to carry metadata (source filename, page
  number where available, chunk index), so source citations work end-to-end in M4.
- US-03: As a developer, I want corrupt or unsupported files to be skipped with a
  logged warning, not crash the whole pipeline.
- US-04: As a developer, I want to configure chunk size and overlap via environment
  variables, not hardcoded values, so I can tune without code changes.

---

## Acceptance Criteria

| # | Criterion | How to verify |
|---|---|---|
| AC-01 | `loader.py` loads a PDF and returns a list of `RawDocument` objects with `content` and `metadata` fields | Unit test with a sample PDF |
| AC-02 | `loader.py` loads a `.md` file and returns a `RawDocument` with correct content | Unit test with sample markdown string |
| AC-03 | `loader.py` skips files with unsupported extensions and logs a warning | Unit test: pass a `.txt` file — no exception, warning logged |
| AC-04 | `loader.py` handles a corrupt/unreadable PDF gracefully (logs error, skips file) | Unit test: pass a file with invalid PDF bytes |
| AC-05 | `chunker.py` splits a long text into chunks where each chunk is ≤ `chunk_size` characters | Unit test: assert `len(chunk.content) <= chunk_size` for all chunks |
| AC-06 | `chunker.py` produces overlap: the end of chunk N and start of chunk N+1 share characters | Unit test: assert overlap region exists between consecutive chunks |
| AC-07 | `chunker.py` attaches `source`, `chunk_index`, and `page` to every chunk's metadata | Unit test: inspect metadata dict on returned chunks |
| AC-08 | `chunker.py` handles an empty document without raising an exception | Unit test: pass empty string — returns empty list |
| AC-09 | `pipeline.py` reads all `.pdf` and `.md` files from a given directory, chunks them, and returns a flat list of `DocumentChunk` objects | Integration test with a temp directory containing one PDF and one markdown file |
| AC-10 | `POST /ingest` returns HTTP 200 with `documents_processed` and `chunks_created` counts | Integration test via TestClient |
| AC-11 | All existing M0 tests still pass | `uv run pytest tests/` exits 0 |

---

## Data Structures

```python
# The raw output of a loader — one per document page or file
class RawDocument:
    content: str        # the full text of this page/file
    metadata: dict      # {"source": "filename.pdf", "page": 0}

# The output of the chunker — what gets passed to the embedder in M2
class DocumentChunk:
    content: str        # the chunk text
    metadata: dict      # {"source": "filename.pdf", "page": 0, "chunk_index": 3}
```

---

## Out of Scope for M1
- No embedding generation (M2)
- No ChromaDB writes (M2)
- No duplicate detection on re-ingest (handled by ChromaDB reset flag in M2)
- No support for `.docx`, `.txt`, or web URLs
