"""Crawl state operations for incremental updates."""

import sqlite3
from dataclasses import dataclass
from typing import List, Optional

from coldcontext.store.db import locked_connection


@dataclass
class CrawlState:
    id: int
    library_id: int
    version_id: int
    url: str
    status_code: Optional[int]
    content_hash: Optional[str]
    last_crawled: str


def upsert_crawl_state(
    library_id: int,
    version_id: int,
    url: str,
    status_code: Optional[int] = None,
    content_hash: Optional[str] = None,
) -> int:
    """Insert or update crawl state for a URL. Returns the row ID."""
    with locked_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO crawl_state (library_id, version_id, url, status_code, content_hash)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(version_id, url) DO UPDATE SET
                status_code = excluded.status_code,
                content_hash = excluded.content_hash,
                last_crawled = CURRENT_TIMESTAMP
            """,
            (library_id, version_id, url, status_code, content_hash),
        )
        return cursor.lastrowid


def get_crawl_state(version_id: int, url: str) -> Optional[CrawlState]:
    """Get crawl state for a specific URL."""
    with locked_connection() as conn:
        row = conn.execute(
            "SELECT * FROM crawl_state WHERE version_id = ? AND url = ?",
            (version_id, url),
        ).fetchone()
        return CrawlState(**dict(row)) if row else None


def list_crawl_states(version_id: int) -> List[CrawlState]:
    """List all crawl states for a version."""
    with locked_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM crawl_state WHERE version_id = ? ORDER BY last_crawled DESC",
            (version_id,),
        ).fetchall()
        return [CrawlState(**dict(row)) for row in rows]


def get_uncrawled_urls(version_id: int, urls: List[str]) -> List[str]:
    """Return URLs that haven't been crawled or have changed content."""
    if not urls:
        return []

    placeholders = ",".join("?" * len(urls))
    with locked_connection() as conn:
        rows = conn.execute(
            f"""
            SELECT url, content_hash FROM crawl_state
            WHERE version_id = ? AND url IN ({placeholders})
            """,
            (version_id, *urls),
        ).fetchall()

    known = {row["url"]: row["content_hash"] for row in rows}
    return [url for url in urls if url not in known]


def delete_crawl_state(version_id: int) -> int:
    """Delete all crawl states for a version."""
    with locked_connection() as conn:
        cursor = conn.execute("DELETE FROM crawl_state WHERE version_id = ?", (version_id,))
        return cursor.rowcount