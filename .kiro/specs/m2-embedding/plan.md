# Plan: M2 — Embedding & Indexing

## Dependencies to add
```
sentence-transformers==3.3.1   # HuggingFace embedding model runner
chromadb==0.6.3                # local vector database
```

Note: sentence-transformers pulls in torch (CPU-only build is ~700MB).
On first run it downloads the all-MiniLM-L6-v2 model weights (~90MB) and
caches them at ~/.cache/huggingface/. Subsequent runs are instant.

## New files

### `src/eka/embedding/base.py` — Abstract interface
```python
class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...
    @property
    @abstractmethod
    def dimension(self) -> int: ...
```
Keeping this abstract means the retriever and pipeline never import
HuggingFace directly — they depend on the interface, not the implementation.
Swapping to Bedrock in M6 is a one-class change.

### `src/eka/embedding/huggingface.py` — HuggingFace implementation
```python
class HuggingFaceEmbedder(EmbeddingProvider):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"): ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...
    @property
    def dimension(self) -> int: return 384
```
Uses `SentenceTransformer.encode()` internally.
Batches are handled by sentence-transformers automatically.

### `src/eka/retrieval/vector_store.py` — ChromaDB wrapper
```python
class VectorStore:
    def __init__(self, path: str, collection_name: str): ...
    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None: ...
    def count(self) -> int: ...
    def reset(self) -> None: ...   # clears the collection (used by --reset flag later)
```
Uses `chromadb.PersistentClient` for disk persistence.
Generates ids as `f"{source}_{page}_{chunk_index}"` — deterministic and
human-readable, making upsert idempotent.

## Modified files

### `src/eka/ingestion/pipeline.py`
- `IngestionPipeline.__init__` gains `embedder: EmbeddingProvider` and
  `vector_store: VectorStore` parameters
- `run()` gains step 3: embed chunks → upsert to vector store
- `build_pipeline()` factory gains optional `persist` flag (default True);
  in tests we pass `persist=False` or use an in-memory ChromaDB

### `src/eka/api/routes.py`
- `/ingest` passes `persist=True` to `build_pipeline()`
- Response message updated to reflect real storage

### `src/eka/config.py`
- No new fields needed — `vector_db_path`, `vector_db_collection`, and
  `embedding_model` already exist from M0

## Implementation Order (TDD)

1. Write failing tests for `HuggingFaceEmbedder` and `VectorStore`
2. Implement `base.py` (abstract class — no tests needed)
3. Implement `HuggingFaceEmbedder` → tests go green
4. Implement `VectorStore` → tests go green
5. Extend `IngestionPipeline` → existing pipeline tests still pass
6. Update `/ingest` route
7. Write integration test: full ingest → ChromaDB query

## Key Technical Decisions

**Why sentence-transformers directly, not via LangChain?**
LangChain wraps sentence-transformers but adds a layer of indirection and
version-coupling that has caused breakage in the past. Using the library directly
gives cleaner error messages, easier debugging, and one fewer abstraction to
explain in an interview.

**Why ChromaDB PersistentClient, not EphemeralClient?**
PersistentClient writes to disk automatically — no manual serialisation.
In tests we point it at `tmp_path` (a temp directory) to avoid touching the real
index. This tests the actual persistence code, not a mock.

**Why upsert over add?**
`collection.add()` throws if an id already exists. `collection.upsert()` is
idempotent. Since `/ingest` is meant to be re-runnable, upsert is the right choice.

**Why batch embedding before upsert?**
sentence-transformers processes texts in batches internally, making `encode()`
on a list faster than calling it once per chunk. We pass all chunk texts at once
and get back all vectors in one call.

**Interview talking point:**
"I built the EmbeddingProvider as an abstract class so the pipeline never imports
HuggingFace directly. In M6, adding Bedrock is just one new class — the pipeline,
retriever, and tests don't change at all. That's the open/closed principle in
practice."
