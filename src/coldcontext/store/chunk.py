"""Chunk CRUD operations and FTS5 search."""

import hashlib
import sqlite3
from dataclasses import dataclass
from typing import List, Optional, Sequence

from coldcontext.store.db import locked_connection


@dataclass
class Chunk:
    id: int
    version_id: int
    chunk_index: int
    title: Optional[str]
    content_hash: str
    source_url: str
    language: Optional[str]
    token_count: int
    created_at: str


@dataclass
class ChunkWithText(Chunk):
    text: str


def compute_chunk_hash(text: str) -> str:
    """Compute SHA256 hash of chunk text."""
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def upsert_chunks(
    version_id: int,
    chunks: List[dict],
) -> List[int]:
    """Insert or update chunks for a version. Returns list of chunk IDs.

    Batched implementation: one transaction, pre-loaded existing index map,
    executemany for updates. Orders of magnitude faster than per-row autocommit.
    """
    if not chunks:
        return []

    with locked_connection() as conn:
        # Load existing chunk_index -> id map once
        existing = {
            row["chunk_index"]: row["id"]
            for row in conn.execute(
                "SELECT id, chunk_index FROM chunks WHERE version_id = ?",
                (version_id,),
            ).fetchall()
        }

        updates = []       # (title, hash, source_url, language, token_count, chunk_index)
        text_updates = []  # (text, chunk_id)
        chunk_ids = []
        new_positions = []  # indices into chunk_ids that need ids from inserts
        new_rows = []       # (chunk_index, title, hash, source_url, language, token_count, text)

        for chunk in chunks:
            chunk_index = chunk["chunk_index"]
            title = chunk.get("title")
            text = chunk["text"]
            source_url = chunk["source_url"]
            language = chunk.get("language")
            token_count = chunk.get("token_count", 0)
            content_hash = compute_chunk_hash(text)

            existing_id = existing.get(chunk_index)
            if existing_id is not None:
                updates.append((title, content_hash, source_url, language, token_count, chunk_index))
                text_updates.append((text, existing_id))
                chunk_ids.append(existing_id)
            else:
                new_positions.append(len(chunk_ids))
                chunk_ids.append(None)
                new_rows.append((chunk_index, title, content_hash, source_url, language, token_count, text))

        begin = not conn.in_transaction
        if begin:
            conn.execute("BEGIN")
        try:
            if updates:
                conn.executemany(
                    """
                    UPDATE chunks
                    SET title = ?, content_hash = ?, source_url = ?, language = ?, token_count = ?
                    WHERE version_id = ? AND chunk_index = ?
                    """,
                    [(t, h, u, l, tc, version_id, ci) for (t, h, u, l, tc, ci) in updates],
                )
            if text_updates:
                conn.executemany(
                    "UPDATE chunk_texts SET text = ? WHERE chunk_id = ?",
                    text_updates,
                )
            for pos, (ci, title, content_hash, source_url, language, token_count, text) in zip(new_positions, new_rows):
                cursor = conn.execute(
                    """
                    INSERT INTO chunks (version_id, chunk_index, title, content_hash, source_url, language, token_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (version_id, ci, title, content_hash, source_url, language, token_count),
                )
                chunk_id = cursor.lastrowid
                conn.execute(
                    "INSERT INTO chunk_texts (chunk_id, text) VALUES (?, ?)",
                    (chunk_id, text),
                )
                chunk_ids[pos] = chunk_id

            # Remove stale chunks beyond the new chunk count
            conn.execute(
                "DELETE FROM chunks WHERE version_id = ? AND chunk_index >= ?",
                (version_id, len(chunks)),
            )
            if begin:
                conn.commit()
        except Exception:
            if begin:
                conn.rollback()
            raise

    return chunk_ids


def get_chunk(chunk_id: int) -> Optional[Chunk]:
    """Get a chunk by ID (without text)."""
    with locked_connection() as conn:
        row = conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        return Chunk(**dict(row)) if row else None


def get_chunk_with_text(chunk_id: int) -> Optional[ChunkWithText]:
    """Get a chunk by ID with its text content."""
    with locked_connection() as conn:
        row = conn.execute(
            """
            SELECT c.*, ct.text
            FROM chunks c
            JOIN chunk_texts ct ON c.id = ct.chunk_id
            WHERE c.id = ?
            """,
            (chunk_id,),
        ).fetchone()
        return ChunkWithText(**dict(row)) if row else None


def get_chunks_by_version(version_id: int) -> List[Chunk]:
    """Get all chunks for a version."""
    with locked_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM chunks WHERE version_id = ? ORDER BY chunk_index",
            (version_id,),
        ).fetchall()
        return [Chunk(**dict(row)) for row in rows]


def get_chunks_with_text_by_version(version_id: int) -> List[ChunkWithText]:
    """Get all chunks for a version with text."""
    with locked_connection() as conn:
        rows = conn.execute(
            """
            SELECT c.*, ct.text
            FROM chunks c
            JOIN chunk_texts ct ON c.id = ct.chunk_id
            WHERE c.version_id = ?
            ORDER BY c.chunk_index
            """,
            (version_id,),
        ).fetchall()
        return [ChunkWithText(**dict(row)) for row in rows]


def get_chunks_by_ids(chunk_ids: Sequence[int]) -> List[ChunkWithText]:
    """Get multiple chunks by their IDs with text."""
    if not chunk_ids:
        return []

    placeholders = ",".join("?" * len(chunk_ids))
    with locked_connection() as conn:
        rows = conn.execute(
            f"""
            SELECT c.*, ct.text
            FROM chunks c
            JOIN chunk_texts ct ON c.id = ct.chunk_id
            WHERE c.id IN ({placeholders})
            """,
            chunk_ids,
        ).fetchall()
        return [ChunkWithText(**dict(row)) for row in rows]


def delete_chunks_not_in(version_id: int, keep_ids: Sequence[int]) -> int:
    """Delete chunks for a version that are not in keep_ids. Returns count deleted."""
    if not keep_ids:
        with locked_connection() as conn:
            cursor = conn.execute("DELETE FROM chunks WHERE version_id = ?", (version_id,))
            return cursor.rowcount

    placeholders = ",".join("?" * len(keep_ids))
    with locked_connection() as conn:
        cursor = conn.execute(
            f"DELETE FROM chunks WHERE version_id = ? AND id NOT IN ({placeholders})",
            (version_id, *keep_ids),
        )
        return cursor.rowcount


def search_fts(query: str, limit: int = 50) -> List[sqlite3.Row]:
    """Search chunks using SQLite FTS5. Returns rows with id, rank, title, content."""
    with locked_connection() as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.version_id, c.chunk_index, c.title, ct.text as content,
                   rank
            FROM chunks_fts
            JOIN chunks c ON chunks_fts.rowid = c.id
            JOIN chunk_texts ct ON c.id = ct.chunk_id
            WHERE chunks_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (query, limit),
        ).fetchall()
        return rows


def get_chunk_hashes(version_id: int) -> List[str]:
    """Get all content hashes for a version (for delta detection)."""
    with locked_connection() as conn:
        rows = conn.execute(
            "SELECT content_hash FROM chunks WHERE version_id = ? ORDER BY chunk_index",
            (version_id,),
        ).fetchall()
        return [row["content_hash"] for row in rows]


def get_chunks_by_source_url(version_id: int, source_url: str) -> List[Chunk]:
    """Get chunks for a specific source URL within a version."""
    with locked_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM chunks WHERE version_id = ? AND source_url = ? ORDER BY chunk_index",
            (version_id, source_url),
        ).fetchall()
        return [Chunk(**dict(row)) for row in rows]