# Plan: M3 — Retrieval

## No new dependencies needed
LanceDB already ships vector search. The embedding model is already installed.
M3 adds zero new packages.

## New files

### `src/eka/retrieval/models.py` — Result dataclass
```python
@dataclass
class RetrievedChunk:
    content: str
    source: str
    page: int
    chunk_index: int
    score: float        # 1 - lancedb_distance (so higher = more similar)
```
Plain dataclass — no pydantic, no LanceDB import. Importable anywhere.

### `src/eka/retrieval/retriever.py` — Retriever class
```python
class Retriever:
    def __init__(self, embedder: EmbeddingProvider, vector_store: VectorStore): ...
    def search(self, query: str, top_k: int = 4) -> list[RetrievedChunk]: ...
```
Steps inside search():
  1. embed query text → 384-dim vector
  2. call vector_store.search(vector, top_k) → raw LanceDB results
  3. convert each result row to RetrievedChunk, compute score
  4. return sorted by score descending

## Modified files

### `src/eka/retrieval/vector_store.py` — add search() method
```python
def search(self, query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
    """Vector similarity search. Returns raw dicts with _distance field."""
```
Uses `table.search(query_vector).limit(top_k).to_arrow().to_pydict()`.

### `src/eka/api/routes.py` — update POST /query
Build a Retriever from settings, call search(), populate QueryResponse.sources.
Answer field stays "Retrieved N chunks. LLM generation coming in M4." for now.

### `src/eka/api/schemas.py` — update QueryResponse
Add `retrieved_chunks: list[RetrievedChunk]` field for the raw retrieval results
visible in the API response during M3 (removed/refactored in M4 once LLM is added).

## Implementation order (TDD)
1. Write RetrievedChunk dataclass
2. Add search() to VectorStore
3. Write failing tests (test_retriever.py, test_m3_query.py)
4. Implement Retriever
5. Wire routes.py
6. Tests go green

## Key Technical Decisions

**Why keep Retriever and VectorStore separate?**
VectorStore owns persistence (write + raw search).
Retriever owns the semantic search logic (embed query, interpret scores, build results).
In M4, the Generator only needs to call Retriever.search() — it doesn't need to know
anything about LanceDB or embeddings. Clean layer boundaries.

**Score = 1 - distance**
LanceDB returns cosine distance (0 = identical, 2 = opposite). We convert to a
similarity score (1 = identical, -1 = opposite, but in practice 0.0–1.0 for
meaningful text). This is more intuitive for the API consumer and for citations
("85% relevant").

**Empty store returns [] not an exception**
The vector store might be empty if /ingest hasn't been called yet. Returning []
is the correct behaviour — the caller (route handler) decides what error to surface.
Raising inside Retriever would make it harder to test and less composable.

**Interview talking point:**
"I separated the Retriever from the VectorStore so that in future I could
swap in a hybrid BM25 + vector retriever without touching the vector store
or the generation layer. The Retriever is the only class that knows both
the embedding model and the vector store — it's the natural seam point."
