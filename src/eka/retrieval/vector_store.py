"""
VectorStore: persists DocumentChunks with embeddings to LanceDB.

LanceDB was chosen over ChromaDB because it ships pre-built wheels for
Python 3.14 on Windows — see ADR-004 for full context.

Storage format:
    Each row in the LanceDB table has:
        id        : str  — "{source}_{page}_{chunk_index}" (deterministic)
        text      : str  — the chunk content
        vector    : list[float] — the embedding vector
        source    : str  — source filename
        page      : int  — 0-indexed page number
        chunk_index: int — position within the document

Why deterministic IDs?
    Upsert uses the id to decide insert-vs-update. Deterministic IDs make
    re-ingestion idempotent — running /ingest twice on the same documents
    produces the same 1x row per chunk, not 2x duplicates.

Interview talking point:
    "I used LanceDB's merge_insert (upsert) so the /ingest endpoint is
    safe to call multiple times. The id is built from source+page+chunk_index
    so it's stable across re-runs as long as the documents don't change."
"""

import logging
from typing import Any

import lancedb
import pyarrow as pa

from eka.ingestion.models import DocumentChunk

logger = logging.getLogger(__name__)


def _make_id(chunk: DocumentChunk) -> str:
    """
    Build a deterministic, human-readable id for a chunk.

    Format: "{source}_{page}_{chunk_index}"
    Spaces and slashes in source names are replaced with underscores
    to keep ids filesystem-safe and easy to log.
    """
    source = str(chunk.metadata.get("source", "unknown")).replace(" ", "_").replace("/", "_")
    page = chunk.metadata.get("page", 0)
    idx = chunk.metadata.get("chunk_index", 0)
    return f"{source}_{page}_{idx}"


# LanceDB schema — all columns explicit so we can do typed upserts
def _make_schema(vector_dim: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("text", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), vector_dim)),
            pa.field("source", pa.string()),
            pa.field("page", pa.int32()),
            pa.field("chunk_index", pa.int32()),
        ]
    )


class VectorStore:
    """
    Persists DocumentChunks with their embeddings to a LanceDB table.

    Args:
        path:            Directory where LanceDB stores its files.
        collection_name: Name of the LanceDB table (equivalent to a collection).
    """

    def __init__(self, path: str, collection_name: str) -> None:
        self._path = path
        self._collection_name = collection_name
        self._db = lancedb.connect(path)
        logger.debug("VectorStore connected to '%s' table '%s'", path, collection_name)

    # ── Write ──────────────────────────────────────────────────────────────────

    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        """
        Insert or update chunks in the vector store.

        If a chunk with the same id already exists, it is overwritten.
        This makes the operation idempotent — safe to call on re-ingest.

        Args:
            chunks:     DocumentChunk objects to store.
            embeddings: Float vectors, one per chunk (same order).

        Raises:
            ValueError: If len(chunks) != len(embeddings).
        """
        if not chunks:
            return

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                "must have the same length"
            )

        # Infer vector dimension from first embedding
        vector_dim = len(embeddings[0])
        schema = _make_schema(vector_dim)

        # Build records
        records: list[dict[str, Any]] = []
        for chunk, vec in zip(chunks, embeddings, strict=True):
            records.append(
                {
                    "id": _make_id(chunk),
                    "text": chunk.content,
                    "vector": [float(x) for x in vec],
                    "source": str(chunk.metadata.get("source", "")),
                    "page": int(str(chunk.metadata.get("page", 0))),
                    "chunk_index": int(str(chunk.metadata.get("chunk_index", 0))),
                }
            )

        table_names = self._db.table_names()

        if self._collection_name not in table_names:
            # First write — create the table
            self._db.create_table(self._collection_name, data=records, schema=schema)
            logger.debug("Created table '%s' with %d rows", self._collection_name, len(records))
        else:
            # Subsequent writes — upsert on id
            table = self._db.open_table(self._collection_name)
            (
                table.merge_insert("id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(records)
            )
            logger.debug("Upserted %d rows into '%s'", len(records), self._collection_name)

        logger.info(
            "VectorStore upsert complete: %d chunks → '%s'",
            len(chunks),
            self._collection_name,
        )

    # ── Read ───────────────────────────────────────────────────────────────────

    def count(self) -> int:
        """Return the number of chunks currently stored."""
        if self._collection_name not in self._db.table_names():
            return 0
        table = self._db.open_table(self._collection_name)
        return int(table.count_rows())

    def search(self, query_vector: list[float], top_k: int = 4) -> list[dict[str, Any]]:
        """
        Find the top-K chunks most similar to query_vector.

        Uses LanceDB's built-in cosine similarity search.
        Returns raw result dicts containing text, source, page,
        chunk_index, and _distance (lower = more similar).

        Args:
            query_vector: Embedded query as a float list (must match
                          the dimension used during ingestion).
            top_k:        Maximum number of results to return.

        Returns:
            List of dicts, each with keys:
                text, source, page, chunk_index, _distance
            Returns [] if the collection doesn't exist or is empty.
        """
        if self._collection_name not in self._db.table_names():
            logger.debug(
                "VectorStore.search: collection '%s' not found — returning []",
                self._collection_name,
            )
            return []

        table = self._db.open_table(self._collection_name)

        arrow_result = table.search(query_vector).limit(top_k).to_arrow()

        if arrow_result.num_rows == 0:
            return []

        raw: dict[str, list[Any]] = arrow_result.to_pydict()

        results: list[dict[str, Any]] = []
        n = len(raw.get("text", []))
        for i in range(n):
            results.append(
                {
                    "text": raw["text"][i],
                    "source": raw["source"][i],
                    "page": raw["page"][i],
                    "chunk_index": raw["chunk_index"][i],
                    "_distance": raw.get("_distance", [1.0] * n)[i],
                }
            )

        logger.debug(
            "VectorStore.search: top_k=%d → %d results from '%s'",
            top_k,
            len(results),
            self._collection_name,
        )
        return results

    def get_ids(self) -> list[str]:
        """Return all stored chunk ids. Used in tests to verify id format."""
        if self._collection_name not in self._db.table_names():
            return []
        table = self._db.open_table(self._collection_name)
        # Use to_pydict() — no pandas dependency required
        data: dict[str, list[object]] = table.to_arrow().to_pydict()
        return [str(v) for v in data.get("id", [])]

    # ── Maintenance ────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """
        Delete all entries from the collection.

        Used when re-ingesting with the --reset flag (M3+) to start fresh
        rather than accumulating stale chunks.
        """
        if self._collection_name in self._db.table_names():
            self._db.drop_table(self._collection_name)
            logger.info("VectorStore: table '%s' dropped (reset)", self._collection_name)
