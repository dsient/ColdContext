"""Store module - SQLite metadata and FTS5 operations."""

from coldcontext.store.db import get_connection, init_database, locked_connection
from coldcontext.store.library import Library, create_library, delete_library, get_library, get_library_by_name, get_library_by_source_url, list_libraries, update_library
from coldcontext.store.version import Version, compute_content_hash, create_version, delete_version, get_latest_version, get_version, get_version_by_library, list_versions, set_latest_version, update_version_fetched, update_version_hash
from coldcontext.store.chunk import Chunk, ChunkWithText, compute_chunk_hash, delete_chunks_not_in, get_chunk, get_chunk_hashes, get_chunk_with_text, get_chunks_by_ids, get_chunks_by_source_url, get_chunks_by_version, get_chunks_with_text_by_version, search_fts, upsert_chunks
from coldcontext.store.crawl_state import CrawlState, delete_crawl_state, get_crawl_state, get_uncrawled_urls, list_crawl_states, upsert_crawl_state

__all__ = [
    # db
    "get_connection",
    "init_database",
    "locked_connection",
    # library
    "Library",
    "create_library",
    "get_library",
    "get_library_by_name",
    "get_library_by_source_url",
    "list_libraries",
    "update_library",
    "delete_library",
    # version
    "Version",
    "create_version",
    "get_version",
    "get_version_by_library",
    "get_latest_version",
    "list_versions",
    "update_version_hash",
    "update_version_fetched",
    "set_latest_version",
    "delete_version",
    "compute_content_hash",
    # chunk
    "Chunk",
    "ChunkWithText",
    "upsert_chunks",
    "get_chunk",
    "get_chunk_with_text",
    "get_chunks_by_version",
    "get_chunks_with_text_by_version",
    "get_chunks_by_ids",
    "get_chunks_by_source_url",
    "delete_chunks_not_in",
    "search_fts",
    "get_chunk_hashes",
    "compute_chunk_hash",
    # crawl_state
    "CrawlState",
    "upsert_crawl_state",
    "get_crawl_state",
    "list_crawl_states",
    "get_uncrawled_urls",
    "delete_crawl_state",
]