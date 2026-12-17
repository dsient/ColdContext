"""Core service layer orchestrating fetch, index, and store."""

import asyncio
import gc
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Optional, Sequence

from coldcontext.config import Settings, get_settings
from coldcontext.fetch import (
    CrawlResult,
    Document,
    SourceType,
    crawl_docs,
    detect_source,
    fetch_github_repo,
    fetch_llms_txt,
    fetch_sitemap,
)
from coldcontext.index import Embedder, Reranker, VectorStore, chunk_document, create_chunker, create_embedder, create_reranker
from coldcontext.store import (
    Chunk,
    ChunkWithText,
    Library,
    Version,
    compute_chunk_hash,
    compute_content_hash,
    create_library,
    create_version,
    delete_chunks_not_in,
    delete_version,
    get_chunk_hashes,
    get_chunks_by_ids,
    get_chunks_with_text_by_version,
    get_latest_version,
    get_library_by_name,
    get_library_by_source_url,
    get_version_by_library,
    list_libraries,
    list_versions,
    set_latest_version,
    update_version_hash,
    upsert_chunks,
    upsert_crawl_state,
)
from coldcontext.store.db import long_lived_connection, locked_connection
from coldcontext.performance import (
    PerformanceConfig,
    PerformanceMetrics,
    PerformanceTimer,
    get_performance_config,
    get_optimal_worker_count,
    parallel_map,
    parallel_map_async,
    process_batches_async,
    run_in_executor,
    get_chunk_executor,
    get_embed_executor,
    get_db_executor,
    LanceDBBatchWriter,
    is_free_threaded,
)


@dataclass
class UpdateResult:
    """Result of an update operation."""
    library_id: int
    version_id: int
    chunks_added: int
    chunks_updated: int
    chunks_removed: int
    source_type: SourceType


@dataclass
class SearchResult:
    """A search result with citation info."""
    library: str
    version: str
    title: Optional[str]
    source_url: str
    text: str
    score: float
    language: Optional[str] = None
    library_id: int = 0
    version_id: int = 0
    chunk_id: int = 0


@dataclass
class LibraryInfo:
    """Library information for listing."""
    id: int
    name: str
    source_type: str
    versions: List[str]
    updated_at: str


@dataclass
class VersionInfo:
    """Version information for listing."""
    id: int
    version: str
    source_url: Optional[str]
    fetched_at: str
    is_latest: bool


@dataclass
class LibraryMatch:
    """Library match for resolve_library_id."""
    library_id: str
    name: str
    source_type: str
    description: Optional[str]
    version_count: int
    latest_version: Optional[str]
    score: float


class ColdContextService:
    """Main service orchestrating all operations."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        # Don't create chunker here - create on demand with fast (non-semantic) mode
        self.embedder = create_embedder(self.settings)
        self.vector_store = VectorStore(str(self.settings.lancedb_path))
        self.reranker = create_reranker(self.settings)

    # --- Library Management ---

    def _get_or_create_library(
        self,
        name: str,
        source_type: SourceType,
        source_url: str,
        repo_owner: Optional[str] = None,
        repo_name: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Library:
        """Get existing library or create new one."""
        # Try by name and source type
        library = get_library_by_name(name, source_type.value)
        if library:
            return library

        # Try by source URL
        library = get_library_by_source_url(source_url)
        if library:
            return library

        # Create new
        library_id = create_library(
            name=name,
            source_type=source_type.value,
            source_url=source_url,
            repo_owner=repo_owner,
            repo_name=repo_name,
            description=description,
        )
        return Library(
            id=library_id,
            name=name,
            source_type=source_type.value,
            source_url=source_url,
            repo_owner=repo_owner,
            repo_name=repo_name,
            description=description,
            created_at="",
            updated_at="",
        )

    def _get_or_create_version(
        self,
        library_id: int,
        version: str,
        source_url: Optional[str] = None,
        is_latest: bool = True,
    ) -> Version:
        """Get existing version or create new one."""
        existing = get_version_by_library(library_id, version)
        if existing:
            if is_latest:
                set_latest_version(library_id, existing.id)
            return existing

        version_id = create_version(
            library_id=library_id,
            version=version,
            source_url=source_url,
            is_latest=is_latest,
        )
        return Version(
            id=version_id,
            library_id=library_id,
            version=version,
            source_url=source_url,
            content_hash=None,
            fetched_at="",
            is_latest=is_latest,
        )

    # --- DB-specific helper methods (accept connection) ---

    def _get_or_create_library_db(
        self,
        conn,
        name: str,
        source_type: SourceType,
        source_url: str,
        repo_owner: Optional[str] = None,
        repo_name: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Library:
        """Get existing library or create new one using provided connection."""
        # Try by name and source type
        row = conn.execute(
            "SELECT * FROM libraries WHERE name = ? AND source_type = ?",
            (name, source_type.value),
        ).fetchone()
        if row:
            library = Library(**dict(row))
            # Update source_url if we have a better one (actual URL vs placeholder)
            if library.source_url != source_url and not library.source_url.startswith("http"):
                conn.execute(
                    "UPDATE libraries SET source_url = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (source_url, library.id),
                )
                library.source_url = source_url
            return library

        # Try by source URL
        row = conn.execute(
            "SELECT * FROM libraries WHERE source_url = ?",
            (source_url,),
        ).fetchone()
        if row:
            return Library(**dict(row))

        # Create new
        cursor = conn.execute(
            """
            INSERT INTO libraries (name, source_type, source_url, repo_owner, repo_name, description)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (name, source_type.value, source_url, repo_owner, repo_name, description),
        )
        library_id = cursor.lastrowid
        return Library(
            id=library_id,
            name=name,
            source_type=source_type.value,
            source_url=source_url,
            repo_owner=repo_owner,
            repo_name=repo_name,
            description=description,
            created_at="",
            updated_at="",
        )

    def _get_or_create_version_db(
        self,
        conn,
        library_id: int,
        version: str,
        source_url: Optional[str] = None,
        is_latest: bool = True,
    ) -> Version:
        """Get existing version or create new one using provided connection."""
        row = conn.execute(
            "SELECT * FROM versions WHERE library_id = ? AND version = ?",
            (library_id, version),
        ).fetchone()
        if row:
            existing = Version(**dict(row))
            if is_latest:
                conn.execute(
                    "UPDATE versions SET is_latest = FALSE WHERE library_id = ?",
                    (library_id,),
                )
                conn.execute(
                    "UPDATE versions SET is_latest = TRUE WHERE id = ?",
                    (existing.id,),
                )
            # Update source_url if we have a better one
            if source_url and existing.source_url != source_url:
                conn.execute(
                    "UPDATE versions SET source_url = ? WHERE id = ?",
                    (source_url, existing.id),
                )
                existing.source_url = source_url
            return existing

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
        version_id = cursor.lastrowid
        return Version(
            id=version_id,
            library_id=library_id,
            version=version,
            source_url=source_url,
            content_hash=None,
            fetched_at="",
            is_latest=is_latest,
        )

    def _upsert_chunks_db(self, conn, version_id: int, chunk_data: list) -> list[int]:
        """Insert or update chunks for a version using provided connection. Returns list of chunk IDs."""
        chunk_ids = []
        for chunk in chunk_data:
            chunk_index = chunk["chunk_index"]
            title = chunk.get("title")
            text = chunk["text"]
            source_url = chunk["source_url"]
            language = chunk.get("language")
            token_count = chunk.get("token_count", 0)

            content_hash = compute_chunk_hash(text)

            # Try to update existing
            cursor = conn.execute(
                """
                UPDATE chunks
                SET title = ?, content_hash = ?, source_url = ?, language = ?, token_count = ?
                WHERE version_id = ? AND chunk_index = ?
                """,
                (title, content_hash, source_url, language, token_count, version_id, chunk_index),
            )

            if cursor.rowcount > 0:
                # Get existing ID
                row = conn.execute(
                    "SELECT id FROM chunks WHERE version_id = ? AND chunk_index = ?",
                    (version_id, chunk_index),
                ).fetchone()
                chunk_id = row["id"]
                # Update text
                conn.execute(
                    "UPDATE chunk_texts SET text = ? WHERE chunk_id = ?",
                    (text, chunk_id),
                )
            else:
                # Insert new
                cursor = conn.execute(
                    """
                    INSERT INTO chunks (version_id, chunk_index, title, content_hash, source_url, language, token_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (version_id, chunk_index, title, content_hash, source_url, language, token_count),
                )
                chunk_id = cursor.lastrowid
                conn.execute(
                    "INSERT INTO chunk_texts (chunk_id, text) VALUES (?, ?)",
                    (chunk_id, text),
                )

            chunk_ids.append(chunk_id)

        return chunk_ids

    def _update_version_hash_db(self, conn, version_id: int, content_hash: str) -> bool:
        """Update the content hash for a version using provided connection."""
        cursor = conn.execute(
            "UPDATE versions SET content_hash = ? WHERE id = ?",
            (content_hash, version_id),
        )
        return cursor.rowcount > 0

    async def _embed_texts_parallel(self, texts: List[str]) -> List[List[float]]:
        """Embed texts in parallel batches for better performance."""
        config = get_performance_config()
        batch_size = config.embed_batch_size
        
        # Split into batches
        batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
        
        # Embed batches in parallel
        async def embed_batch(batch):
            return await run_in_executor(
                self.embedder.embed, batch,
                executor=get_embed_executor()
            )
        
        # Process batches in parallel
        batch_results = await parallel_map_async(
            embed_batch, batches, max_concurrent=config.max_embed_workers
        )
        
        # Flatten results
        all_vectors = []
        for batch_vectors in batch_results:
            all_vectors.extend(batch_vectors)
        
        return all_vectors

    # --- Update ---

    async def update(
        self,
        library: str,
        source: str = "auto",
        version: str = "latest",
        force: bool = False,
        url: Optional[str] = None,
    ) -> UpdateResult:
        """Fetch, chunk, embed, and index a library version."""
        # Parse source
        source_type = SourceType(source) if source != "auto" else SourceType.UNKNOWN

        # Detect source if auto
        if source_type == SourceType.UNKNOWN:
            source_info = await detect_source(library)
            source_type = source_info.source_type
            # Use detected info
            repo_owner = source_info.repo_owner
            repo_name = source_info.repo_name
            repo_ref = source_info.repo_ref or version
            base_url = source_info.base_url
        else:
            # For explicit source, try to parse
            repo_owner = repo_name = repo_ref = None
            
            # Known documentation URLs for common libraries
            DOC_URLS = {
                "click": "https://click.palletsprojects.com/",
                "flask": "https://flask.palletsprojects.com/",
                "django": "https://docs.djangoproject.com/",
                "fastapi": "https://fastapi.tiangolo.com/",
                "pydantic": "https://docs.pydantic.dev/",
                "requests": "https://requests.readthedocs.io/en/latest/",
                "httpx": "https://www.python-httpx.org/",
                "sqlalchemy": "https://docs.sqlalchemy.org/",
                "pytest": "https://docs.pytest.org/",
                "rich": "https://rich.readthedocs.io/en/stable/",
                "typer": "https://typer.tiangolo.com/",
                "uvicorn": "https://www.uvicorn.org/",
                "starlette": "https://www.starlette.io/",
                "pydantic-settings": "https://docs.pydantic.dev/latest/concepts/pydantic_settings/",
            }
            
            base_url = url or DOC_URLS.get(library.lower(), library)
            
            if source_type == SourceType.GITHUB:
                # Parse GitHub URL - supports formats:
                # - github.com/owner/repo
                # - owner/repo
                import re
                match = re.search(r"github\.com[:/]([^/]+)/([^/]+)", library)
                if not match:
                    match = re.match(r"([^/]+)/([^/]+)", library)
                if match:
                    repo_owner, repo_name = match.groups()
                    repo_name = repo_name.replace(".git", "")
                    repo_ref = version

        # Fetch documents based on source type (outside DB transaction)
        documents: List[Document] = []

        if source_type == SourceType.GITHUB and repo_owner and repo_name:
            documents = await fetch_github_repo(repo_owner, repo_name, repo_ref)
        elif source_type == SourceType.LLMS_TXT:
            # Would need llms.txt URL from detection
            pass
        elif source_type == SourceType.SITEMAP:
            # Would need sitemap URL from detection
            pass
        elif source_type == SourceType.CONTEXT7:
            documents = await fetch_github_repo("", "", "")  # Placeholder
        else:
            # HTML crawl - limit pages for speed
            async for result in crawl_docs(base_url, max_pages=100):
                if result.document:
                    documents.append(result.document)

        if not documents:
            # Still need to create library/version records
            with locked_connection() as conn:
                lib = self._get_or_create_library_db(
                    conn, library, source_type, base_url, repo_owner, repo_name
                )
                ver = self._get_or_create_version_db(conn, lib.id, version, base_url, is_latest=True)
            return UpdateResult(
                library_id=lib.id,
                version_id=ver.id,
                chunks_added=0,
                chunks_updated=0,
                chunks_removed=0,
                source_type=source_type,
            )

        # If force, delete existing version data for re-indexing
        if force:
            with locked_connection() as conn:
                # Get existing version
                row = conn.execute(
                    "SELECT id FROM versions WHERE library_id = (SELECT id FROM libraries WHERE name = ? AND source_type = ?) AND version = ?",
                    (library, source_type.value, version),
                ).fetchone()
                if row:
                    ver_id = row["id"]
                    # Delete chunks and crawl states
                    conn.execute("DELETE FROM chunks WHERE version_id = ?", (ver_id,))
                    conn.execute("DELETE FROM crawl_state WHERE version_id = ?", (ver_id,))
                    # Drop vector table
                    self.vector_store.drop_version_table(ver_id)

        # Process documents: chunk, embed (outside DB transaction)
        # Use performance metrics tracking
        metrics = PerformanceMetrics()
        
        # Use semantic chunking if configured (slower but better quality)
        use_semantic = self.settings.semantic_chunking
        config = get_performance_config()
        
        # Parallel chunking - process documents in parallel
        async def chunk_single_doc(doc: Document):
            chunks = await run_in_executor(
                chunk_document, doc.markdown, use_semantic=use_semantic,
                executor=get_chunk_executor()
            )
            return [
                (chunk, doc.url, doc.title, doc.language)
                for chunk in chunks
            ]
        
        with PerformanceTimer(metrics, "chunk_time"):
            chunk_results = await parallel_map_async(
                chunk_single_doc, documents, max_concurrent=config.max_chunk_workers
            )
        
        # Force garbage collection after chunking to free memory
        gc.collect()
        
        # Flatten results
        all_chunks = []
        all_texts = []
        all_chunk_indices = []
        all_source_urls = []
        all_titles = []
        all_languages = []
        
        for doc_chunks in chunk_results:
            for chunk_idx, (chunk, source_url, title, language) in enumerate(doc_chunks):
                all_chunks.append(chunk)
                all_texts.append(chunk.text)
                all_chunk_indices.append(chunk_idx)
                all_source_urls.append(source_url)
                all_titles.append(title or f"Section {chunk_idx}")
                all_languages.append(language)

        if not all_chunks:
            with locked_connection() as conn:
                lib = self._get_or_create_library_db(
                    conn, library, source_type, base_url, repo_owner, repo_name
                )
                ver = self._get_or_create_version_db(conn, lib.id, version, base_url, is_latest=True)
            return UpdateResult(
                library_id=lib.id,
                version_id=ver.id,
                chunks_added=0,
                chunks_updated=0,
                chunks_removed=0,
                source_type=source_type,
            )

        metrics.items_processed = len(all_texts)
        
        # Parallel embedding in batches
        with PerformanceTimer(metrics, "embed_time"):
            vectors = await self._embed_texts_parallel(all_texts)
        
        # Force garbage collection after embedding
        gc.collect()
        
        # Prepare chunk data for storage
        chunk_data = []
        for i, (chunk, text, source_url, title, lang) in enumerate(zip(
            all_chunks, all_texts, all_source_urls, all_titles, all_languages
        )):
            chunk_data.append({
                "chunk_index": i,
                "title": title,
                "text": text,
                "source_url": source_url,
                "language": lang,
                "token_count": chunk.token_count,
            })

        # Do all database operations within a single long-lived connection
        with long_lived_connection() as conn:
            # Get or create library
            lib = self._get_or_create_library_db(
                conn, library, source_type, base_url, repo_owner, repo_name
            )

            # Get or create version
            ver = self._get_or_create_version_db(conn, lib.id, version, base_url, is_latest=True)

            # Save crawl states
            for result in documents:
                # We don't have crawl results here, skip for now
                pass

            # Upsert chunks to SQLite
            chunk_ids = self._upsert_chunks_db(conn, ver.id, chunk_data)

            # Remove stale chunks if the new content has fewer chunks
            conn.execute(
                "DELETE FROM chunks WHERE version_id = ? AND chunk_index >= ?",
                (ver.id, len(chunk_ids)),
            )

            # Compute content hash for delta detection
            chunk_hashes = [compute_chunk_hash(text) for text in all_texts]
            content_hash = compute_content_hash(chunk_hashes)
            self._update_version_hash_db(conn, ver.id, content_hash)

                # Upsert to LanceDB (outside SQLite transaction) - use batch for large datasets
            if len(chunk_ids) > 1000:
                self.vector_store.upsert_chunks_batch(
                    library_id=lib.id,
                    version_id=ver.id,
                    chunk_ids=chunk_ids,
                    chunk_indices=list(range(len(chunk_ids))),
                    vectors=vectors,
                    texts=all_texts,
                    batch_size=1000,
                )
            else:
                self.vector_store.upsert_chunks(
                    library_id=lib.id,
                    version_id=ver.id,
                    chunk_ids=chunk_ids,
                    chunk_indices=list(range(len(chunk_ids))),
                    vectors=vectors,
                    texts=all_texts,
                )

        # Force garbage collection after database operations
        gc.collect()

        return UpdateResult(
            library_id=lib.id,
            version_id=ver.id,
            chunks_added=len(chunk_ids),
            chunks_updated=0,
            chunks_removed=0,
            source_type=source_type,
        )

    # --- Search ---

    def find(
        self,
        query: str,
        library: Optional[str] = None,
        version: Optional[str] = None,
        top_k: int = 10,
    ) -> List[SearchResult]:
        """Hybrid search across libraries/versions."""
        # Determine target versions
        target_versions = self._resolve_versions(library, version)
        if not target_versions:
            return []

        # Embed query
        query_vector = self.embedder.embed_single(query)

        # Parallel search across versions
        all_candidates = []
        
        def search_version(args):
            lib_id, ver_id = args
            results = self.vector_store.hybrid_search(
                library_id=lib_id,
                version_id=ver_id,
                query=query,
                query_vector=query_vector,
                limit=self.settings.vector_limit,
            )
            for r in results:
                r["_library_id"] = lib_id
                r["_version_id"] = ver_id
            return results
        
        # Use thread pool for parallel search
        with ThreadPoolExecutor(max_workers=min(len(target_versions), 4)) as executor:
            futures = [executor.submit(search_version, args) for args in target_versions]
            for future in as_completed(futures):
                all_candidates.extend(future.result())

        # Deduplicate by chunk ID (keep best score)
        seen = {}
        for r in all_candidates:
            chunk_id = r.get("id")
            score = r.get("_relevance_score", 0)
            if chunk_id not in seen or score > seen[chunk_id].get("_relevance_score", 0):
                seen[chunk_id] = r

        candidates = list(seen.values())

        # Rerank
        if candidates:
            passages = [{
                "id": c.get("id"),
                "text": c.get("text", ""),
                "meta": {"library_id": c.get("_library_id"), "version_id": c.get("_version_id")},
            } for c in candidates]

            reranked = self.reranker.rerank(query, passages, top_k=top_k)

            # Convert to SearchResult
            results = []
            for r in reranked:
                meta = r.get("meta", {})
                lib = self._get_library(meta.get("library_id"))
                ver = self._get_version(meta.get("version_id"))

                results.append(SearchResult(
                    library=lib.name if lib else "unknown",
                    version=ver.version if ver else "unknown",
                    title=None,  # Would need to fetch from SQLite
                    source_url="",  # Would need to fetch from SQLite
                    text=r.get("text", ""),
                    score=r.get("score", 0),
                    library_id=meta.get("library_id", 0),
                    version_id=meta.get("version_id", 0),
                    chunk_id=r.get("id", 0),
                ))

            return results

        return []

    def get(
        self,
        library: str,
        version: Optional[str] = None,
        topic: Optional[str] = None,
        top_k: int = 5,
    ) -> List[SearchResult]:
        """Get documentation for a specific library/version."""
        # Find library
        lib = None
        for l in list_libraries():
            if l.name.lower() == library.lower():
                lib = l
                break

        if not lib:
            return []

        # Find version
        ver = None
        if version:
            ver = get_version_by_library(lib.id, version)
        else:
            ver = get_latest_version(lib.id)

        if not ver:
            return []

        # Search within this version
        query = topic or library
        return self.find(query, library=lib.name, version=ver.version, top_k=top_k)

    def list_sources(self) -> List[LibraryInfo]:
        """List all indexed libraries with versions."""
        libraries = list_libraries()
        result = []

        for lib in libraries:
            versions = list_versions(lib.id)
            version_strings = [v.version for v in versions]
            updated_at = versions[0].fetched_at if versions else lib.updated_at

            result.append(LibraryInfo(
                id=lib.id,
                name=lib.name,
                source_type=lib.source_type,
                versions=version_strings,
                updated_at=updated_at,
            ))

        return result

    def list_versions(self, library: str) -> List[VersionInfo]:
        """List versions for a library."""
        lib = get_library_by_name(library, "github")  # Try default
        if not lib:
            for l in list_libraries():
                if l.name.lower() == library.lower():
                    lib = l
                    break

        if not lib:
            return []

        versions = list_versions(lib.id)
        return [
            VersionInfo(
                id=v.id,
                version=v.version,
                source_url=v.source_url,
                fetched_at=v.fetched_at,
                is_latest=v.is_latest,
            )
            for v in versions
        ]

    def remove(self, library: str, version: Optional[str] = None) -> bool:
        """Remove a library or specific version."""
        lib = None
        for l in list_libraries():
            if l.name.lower() == library.lower():
                lib = l
                break

        if not lib:
            return False

        if version:
            ver = get_version_by_library(lib.id, version)
            if ver:
                # Drop vector table
                self.vector_store.drop_table(lib.id, ver.id)
                # Delete version (cascades to chunks)
                delete_version(ver.id)
                return True
            return False
        else:
            # Remove all versions and library
            for ver in list_versions(lib.id):
                self.vector_store.drop_table(lib.id, ver.id)
            # Delete library (cascades)
            from coldcontext.store import delete_library
            delete_library(lib.id)
            return True

    def resolve_library(self, library_name: str, query: str) -> List[LibraryMatch]:
        """Resolve library name to matches (for MCP)."""
        matches = []
        for lib in list_libraries():
            # Simple name matching
            score = 0.0
            if library_name.lower() in lib.name.lower():
                score = 1.0
            elif lib.name.lower() in library_name.lower():
                score = 0.8

            if score > 0:
                versions = list_versions(lib.id)
                latest = get_latest_version(lib.id)

                matches.append(LibraryMatch(
                    library_id=f"{lib.name}",
                    name=lib.name,
                    source_type=lib.source_type,
                    description=lib.description,
                    version_count=len(versions),
                    latest_version=latest.version if latest else None,
                    score=score,
                ))

        # Sort by score
        matches.sort(key=lambda x: x.score, reverse=True)
        return matches[:10]

    # --- Helpers ---

    def _resolve_versions(self, library: Optional[str], version: Optional[str]) -> List[tuple]:
        """Resolve library/version to list of (library_id, version_id) tuples."""
        targets = []

        if library:
            lib = get_library_by_name(library, "github")
            if not lib:
                for l in list_libraries():
                    if l.name.lower() == library.lower():
                        lib = l
                        break

            if lib:
                if version:
                    ver = get_version_by_library(lib.id, version)
                    if ver:
                        targets.append((lib.id, ver.id))
                else:
                    ver = get_latest_version(lib.id)
                    if ver:
                        targets.append((lib.id, ver.id))
        else:
            # All libraries, latest versions
            for lib in list_libraries():
                ver = get_latest_version(lib.id)
                if ver:
                    targets.append((lib.id, ver.id))

        return targets

    def _get_library(self, library_id: int) -> Optional[Library]:
        from coldcontext.store import get_library
        return get_library(library_id)

    def _get_version(self, version_id: int) -> Optional[Version]:
        from coldcontext.store import get_version
        return get_version(version_id)