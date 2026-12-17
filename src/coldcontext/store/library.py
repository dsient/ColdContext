"""Library CRUD operations."""

import sqlite3
from dataclasses import dataclass
from typing import List, Optional

from coldcontext.store.db import locked_connection


@dataclass
class Library:
    id: int
    name: str
    source_type: str
    source_url: str
    repo_owner: Optional[str]
    repo_name: Optional[str]
    description: Optional[str]
    created_at: str
    updated_at: str


def create_library(
    name: str,
    source_type: str,
    source_url: str,
    repo_owner: Optional[str] = None,
    repo_name: Optional[str] = None,
    description: Optional[str] = None,
) -> int:
    """Create a new library. Returns the library ID."""
    with locked_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO libraries (name, source_type, source_url, repo_owner, repo_name, description)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (name, source_type, source_url, repo_owner, repo_name, description),
        )
        return cursor.lastrowid


def get_library(library_id: int) -> Optional[Library]:
    """Get a library by ID."""
    with locked_connection() as conn:
        row = conn.execute("SELECT * FROM libraries WHERE id = ?", (library_id,)).fetchone()
        return Library(**dict(row)) if row else None


def get_library_by_name(name: str, source_type: str) -> Optional[Library]:
    """Get a library by name and source type."""
    with locked_connection() as conn:
        row = conn.execute(
            "SELECT * FROM libraries WHERE name = ? AND source_type = ?",
            (name, source_type),
        ).fetchone()
        return Library(**dict(row)) if row else None


def get_library_by_source_url(source_url: str) -> Optional[Library]:
    """Get a library by source URL."""
    with locked_connection() as conn:
        row = conn.execute("SELECT * FROM libraries WHERE source_url = ?", (source_url,)).fetchone()
        return Library(**dict(row)) if row else None


def list_libraries() -> List[Library]:
    """List all libraries."""
    with locked_connection() as conn:
        rows = conn.execute("SELECT * FROM libraries ORDER BY name").fetchall()
        return [Library(**dict(row)) for row in rows]


def update_library(library_id: int, **kwargs) -> bool:
    """Update library fields. Returns True if updated."""
    allowed_fields = {"name", "source_url", "repo_owner", "repo_name", "description"}
    updates = {k: v for k, v in kwargs.items() if k in allowed_fields and v is not None}
    if not updates:
        return False

    updates["updated_at"] = "CURRENT_TIMESTAMP"
    set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
    values = list(updates.values()) + [library_id]

    with locked_connection() as conn:
        cursor = conn.execute(
            f"UPDATE libraries SET {set_clause} WHERE id = ?",
            values,
        )
        return cursor.rowcount > 0


def delete_library(library_id: int) -> bool:
    """Delete a library and all its versions/chunks (cascades)."""
    with locked_connection() as conn:
        cursor = conn.execute("DELETE FROM libraries WHERE id = ?", (library_id,))
        return cursor.rowcount > 0