# Plan: M1 — Ingestion & Chunking

## Dependencies to add
```
pypdf              # PDF text extraction — pure Python, no system deps
langchain-text-splitters  # RecursiveCharacterTextSplitter
langchain-community       # document loader base classes
```

## Implementation Order (TDD)

### Step 1 — Data models
File: `src/eka/ingestion/models.py`
Define `RawDocument` and `DocumentChunk` as plain dataclasses.
No external dependencies — importable anywhere, easy to test.

### Step 2 — Write failing tests FIRST (TDD)
Files:
- `tests/unit/test_chunker.py` — 6 tests (size, overlap, metadata, empty input, single short doc, multi-page)
- `tests/unit/test_loader.py`  — 5 tests (PDF load, MD load, unsupported ext, corrupt PDF, empty dir)

All tests will fail at this point because the modules are stubs.

### Step 3 — Implement chunker.py
```python
class DocumentChunker:
    def __init__(self, chunk_size: int, chunk_overlap: int): ...
    def chunk(self, doc: RawDocument) -> list[DocumentChunk]: ...
    def chunk_many(self, docs: list[RawDocument]) -> list[DocumentChunk]: ...
```
Uses `RecursiveCharacterTextSplitter` from langchain-text-splitters.
Separators: ["\n\n", "\n", ". ", " ", ""] — tries paragraph breaks first.

### Step 4 — Implement loader.py
```python
class DocumentLoader:
    def load_pdf(self, path: Path) -> list[RawDocument]: ...   # one RawDoc per page
    def load_markdown(self, path: Path) -> list[RawDocument]: ... # one RawDoc per file
    def load_directory(self, directory: Path) -> list[RawDocument]: ...  # dispatches by ext
```
- PDF: use `pypdf.PdfReader`, iterate pages, extract text
- Markdown: read raw text, treat whole file as one RawDocument
- Unsupported extension: log warning, return empty list (no exception)
- Corrupt PDF: catch `pypdf.errors.PdfReadError`, log error, return empty list

### Step 5 — Implement pipeline.py
```python
class IngestionPipeline:
    def __init__(self, loader: DocumentLoader, chunker: DocumentChunker): ...
    def run(self, data_dir: Path) -> list[DocumentChunk]: ...
```
Thin orchestration: calls `loader.load_directory()` → `chunker.chunk_many()`.
Returns flat list of `DocumentChunk` objects.

### Step 6 — Wire into API route
Update `src/eka/api/routes.py`:
- `POST /ingest` calls `IngestionPipeline.run(settings.data_raw_dir)`
- Returns `IngestResponse(documents_processed=N, chunks_created=M)`
- Add `data_raw_dir: str = "./data/raw"` to `Settings`

### Step 7 — Integration test
File: `tests/integration/test_ingestion_pipeline.py`
- Create a temp directory with a real markdown file and a minimal PDF
- Run `IngestionPipeline.run(tmp_dir)`
- Assert chunks > 0, all chunks have metadata, chunk sizes within bounds

## Key Technical Decisions

**Why one RawDocument per PDF page (not per file)?**
PDF pages are natural semantic boundaries. Chunking across page breaks often produces
incoherent chunks. Starting each page fresh gives the splitter a clean input.
Also preserves page number in metadata for accurate source citation.

**Why RecursiveCharacterTextSplitter over TokenTextSplitter?**
- `chunk_size=512` means characters, not tokens. Characters are deterministic —
  no tokenizer needed as a dependency in M1.
- Recursive splitting respects paragraph/sentence structure, producing more coherent chunks.
- Token-based splitting is more accurate for LLM context limits but adds a tokenizer
  dependency. We can switch in M2 if needed once the embedder is chosen.

**Why dataclasses for RawDocument and DocumentChunk?**
- Zero dependencies — importable without langchain, pydantic, or any external lib
- Lightweight, readable, easy to test
- Can be upgraded to Pydantic models later without changing callers (same field names)

**Interview talking point — chunk size justification:**
"I chose 512 characters as the default based on the all-MiniLM-L6-v2 embedding model's
optimal input range (~256 tokens ≈ ~400-600 chars). The 50-character overlap prevents
meaning loss at chunk boundaries. I documented this in ADR-003 and made both values
configurable via environment variables so they can be tuned without code changes."
