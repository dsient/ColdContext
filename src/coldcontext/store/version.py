"""Version CRUD operations."""

import hashlib
import sqlite3
from dataclasses import dataclass
from typing import List, Optional

from coldcontext.store.db import locked_connection


@dataclass
class Version:
    id: int
    library_id: int
    version: str
    source_url: Optional[str]
    content_hash: Optional[str]
    fetched_at: str
    is_latest: bool


def create_version(
    library_id: int,
    version: str,
    source_url: Optional[str] = None,
    is_latest: bool = False,
) -> int:
    """Create a new version for a library. Returns the version ID."""
    with locked_connection() as conn:
        # If this is latest, unset previous latest
        if is_latest:
            conn.execute(
                "UPDATE versions SET is_latest = FALSE WHERE library_id = ?",
                (library_id,),
            )

        cursor = conn.execute(
            """
            INSERT INTO versions (library_id, version, source_url, is_latest)
            VALUES (?, ?, ?, ?)
            """,
            (library_id, version, source_url, is_latest),
        )
        return cursor.lastrowid


def get_version(version_id: int) -> Optional[Version]:
    """Get a version by ID."""
    with locked_connection() as conn:
        row = conn.execute("SELECT * FROM versions WHERE id = ?", (version_id,)).fetchone()
        return Version(**dict(row)) if row else None


def get_version_by_library(library_id: int, version: str) -> Optional[Version]:
    """Get a version by library ID and version string."""
    with locked_connection() as conn:
        row = conn.execute(
            "SELECT * FROM versions WHERE library_id = ? AND version = ?",
            (library_id, version),
        ).fetchone()
        return Version(**dict(row)) if row else None


def get_latest_version(library_id: int) -> Optional[Version]:
    """Get the latest version for a library."""
    with locked_connection() as conn:
        row = conn.execute(
            "SELECT * FROM versions WHERE library_id = ? AND is_latest = TRUE",
            (library_id,),
        ).fetchone()
        return Version(**dict(row)) if row else None


def list_versions(library_id: int) -> List[Version]:
    """List all versions for a library."""
    with locked_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM versions WHERE library_id = ? ORDER BY fetched_at DESC",
            (library_id,),
        ).fetchall()
        return [Version(**dict(row)) for row in rows]


def update_version_hash(version_id: int, content_hash: str) -> bool:
    """Update the content hash for a version."""
    with locked_connection() as conn:
        cursor = conn.execute(
            "UPDATE versions SET content_hash = ? WHERE id = ?",
            (content_hash, version_id),
        )
        return cursor.rowcount > 0


def update_version_fetched(version_id: int) -> bool:
    """Update the fetched_at timestamp for a version."""
    with locked_connection() as conn:
        cursor = conn.execute(
            "UPDATE versions SET fetched_at = CURRENT_TIMESTAMP WHERE id = ?",
            (version_id,),
        )
        return cursor.rowcount > 0


def set_latest_version(library_id: int, version_id: int) -> bool:
    """Mark a version as the latest for its library."""
    with locked_connection() as conn:
        conn.execute(
            "UPDATE versions SET is_latest = FALSE WHERE library_id = ?",
            (library_id,),
        )
        cursor = conn.execute(
            "UPDATE versions SET is_latest = TRUE WHERE id = ?",
            (version_id,),
        )
        return cursor.rowcount > 0


def delete_version(version_id: int) -> bool:
    """Delete a version and its chunks (cascades)."""
    with locked_connection() as conn:
        cursor = conn.execute("DELETE FROM versions WHERE id = ?", (version_id,))
        return cursor.rowcount > 0


def compute_content_hash(chunk_hashes: List[str]) -> str:
    """Compute aggregate content hash from sorted chunk hashes."""
    combined = "".join(sorted(chunk_hashes))
    return hashlib.sha256(combined.encode()).hexdigest()[:32]