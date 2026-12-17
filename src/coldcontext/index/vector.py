"""LanceDB vector store with hybrid search."""

import lancedb
import numpy as np
from lancedb.index import FTS
from lancedb.rerankers import RRFReranker
from typing import List, Optional, Dict, Any

from coldcontext.config import get_settings


class VectorStore:
    """LanceDB vector store with hybrid search capabilities."""

    def __init__(self, db_path: Optional[str] = None):
        settings = get_settings()
        self.db_path = db_path or str(settings.lancedb_path)
        self.db = lancedb.connect(self.db_path)
        self.reranker = RRFReranker()

    def _table_name(self, library_id: int, version_id: int) -> str:
        """Generate table name for a library version."""
        return f"vectors_{library_id}_{version_id}"

    def get_table(self, library_id: int, version_id: int, create: bool = True, dim: int = 384):
        """Get or create a table for a library version."""
        name = self._table_name(library_id, version_id)

        if name in self.db.table_names():
            return self.db.open_table(name)

        if not create:
            return None

        # Create table with initial schema using the embedding dimension
        table = self.db.create_table(
            name,
            data=[{
                "id": 0,
                "library_id": library_id,
                "version_id": version_id,
                "chunk_index": 0,
                "vector": [0.0] * dim,
                "text": "",
            }],
            mode="overwrite",
        )
        # Delete the dummy row
        table.delete("id = 0")

        # Create FTS index on text column
        table.create_index("text", config=FTS())

        return table

    def _clear_version_rows(self, table, version_id: int) -> None:
        """Remove all rows for a version from its table (fast single-delete)."""
        try:
            if table.count_rows() > 0:
                table.delete(f"version_id = {version_id}")
        except Exception:
            pass

    def _make_rows(self, library_id, version_id, chunk_ids, chunk_indices, vectors, texts):
        rows = []
        for chunk_id, chunk_idx, vector, text in zip(chunk_ids, chunk_indices, vectors, texts):
            vec = vector.tolist() if hasattr(vector, "tolist") else list(vector)
            rows.append({
                "id": int(chunk_id),
                "library_id": int(library_id),
                "version_id": int(version_id),
                "chunk_index": int(chunk_idx),
                "vector": vec,
                "text": text,
            })
        return rows

    def _vector_dim(self, vectors) -> int:
        try:
            first = vectors[0]
            return len(first)
        except Exception:
            return 384

    def upsert_chunks(
        self,
        library_id: int,
        version_id: int,
        chunk_ids: List[int],
        chunk_indices: List[int],
        vectors: np.ndarray,
        texts: List[str],
    ) -> None:
        """Rewrite all chunks for a version in the vector table."""
        if not chunk_ids:
            return
        dim = self._vector_dim(vectors)
        table = self.get_table(library_id, version_id, dim=dim)
        self._clear_version_rows(table, version_id)
        data = self._make_rows(library_id, version_id, chunk_ids, chunk_indices, vectors, texts)
        if data:
            table.add(data)
            self._refresh_fts(table)

    def upsert_chunks_batch(
        self,
        library_id: int,
        version_id: int,
        chunk_ids: List[int],
        chunk_indices: List[int],
        vectors: np.ndarray,
        texts: List[str],
        batch_size: int = 1000,
    ) -> None:
        """Rewrite chunks for a version in batches for better performance with large datasets."""
        if not chunk_ids:
            return
        dim = self._vector_dim(vectors)
        table = self.get_table(library_id, version_id, dim=dim)
        self._clear_version_rows(table, version_id)

        total = len(chunk_ids)
        for i in range(0, total, batch_size):
            end = min(i + batch_size, total)
            data = self._make_rows(
                library_id, version_id,
                chunk_ids[i:end], chunk_indices[i:end], vectors[i:end], texts[i:end],
            )
            if data:
                table.add(data)
        self._refresh_fts(table)

    def _refresh_fts(self, table) -> None:
        """Optimize table so the FTS index includes all new rows."""
        try:
            table.optimize()
        except Exception:
            pass

    def append_chunks(
        self,
        library_id: int,
        version_id: int,
        chunk_ids: List[int],
        chunk_indices: List[int],
        vectors: np.ndarray,
        texts: List[str],
        replace: bool = False,
    ) -> None:
        """Append a batch of chunks to the vector table (optionally clearing existing rows first)."""
        if not chunk_ids:
            return
        dim = self._vector_dim(vectors)
        table = self.get_table(library_id, version_id, dim=dim)
        if replace:
            self._clear_version_rows(table, version_id)
        data = self._make_rows(library_id, version_id, chunk_ids, chunk_indices, vectors, texts)
        if data:
            table.add(data)

    def optimize_version(self, library_id: int, version_id: int) -> None:
        """Optimize the table for a version (refresh FTS index after incremental appends)."""
        table = self.get_table(library_id, version_id, create=False)
        if table is not None:
            self._refresh_fts(table)

    def hybrid_search(
        self,
        library_id: int,
        version_id: int,
        query: str,
        query_vector: np.ndarray,
        limit: int = 10,
        prefilter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Perform hybrid vector + FTS search with RRF reranking."""
        table = self.get_table(library_id, version_id, create=False)
        if table is None:
            return []

        try:
            # Build query
            search = table.search(query_type="hybrid") \
                .vector(query_vector.tolist()) \
                .text(query) \
                .rerank(self.reranker) \
                .limit(limit)

            if prefilter:
                search = search.where(prefilter, prefilter=True)

            results = search.to_list()
            return results
        except Exception:
            return []

    def vector_search(
        self,
        library_id: int,
        version_id: int,
        query_vector: np.ndarray,
        limit: int = 50,
        prefilter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Pure vector similarity search."""
        table = self.get_table(library_id, version_id, create=False)
        if table is None:
            return []

        try:
            search = table.search(query_type="vector") \
                .vector(query_vector.tolist()) \
                .limit(limit)

            if prefilter:
                search = search.where(prefilter, prefilter=True)

            results = search.to_list()
            return results
        except Exception:
            return []

    def fts_search(
        self,
        library_id: int,
        version_id: int,
        query: str,
        limit: int = 50,
        prefilter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Pure full-text search."""
        table = self.get_table(library_id, version_id, create=False)
        if table is None:
            return []

        try:
            search = table.search(query_type="fts") \
                .text(query) \
                .limit(limit)

            if prefilter:
                search = search.where(prefilter, prefilter=True)

            results = search.to_list()
            return results
        except Exception:
            return []

    def delete_chunks(self, library_id: int, version_id: int, chunk_ids: List[int]) -> None:
        """Delete chunks from the vector table."""
        table = self.get_table(library_id, version_id, create=False)
        if table is None:
            return

        for chunk_id in chunk_ids:
            try:
                table.delete(f"id = {chunk_id}")
            except Exception:
                pass

    def drop_table(self, library_id: int, version_id: int) -> None:
        """Drop the entire table for a library version."""
        name = self._table_name(library_id, version_id)
        if name in self.db.table_names():
            self.db.drop_table(name)

    def drop_version_table(self, version_id: int) -> None:
        """Drop all tables for a specific version_id across all libraries."""
        for name in self.db.table_names():
            if name.endswith(f"_{version_id}"):
                self.db.drop_table(name)

    def list_tables(self) -> List[str]:
        """List all vector tables."""
        return self.db.table_names()