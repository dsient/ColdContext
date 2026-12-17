"""High-performance streaming pipeline for ColdContext.

Stages (overlapped, bounded queues):
  FETCH  -> CHUNK -> EMBED -> STORE

Per library, processing is a small async pipeline:
  - fetch producer streams documents (crawler or GitHub)
  - chunk consumer chunks docs into chunks (reuses one chunker)
  - embed consumer batches chunks and computes embeddings
  - store consumer flushes batches to SQLite and LanceDB in transactions

This overlaps network/parse work with CPU-bound embedding and DB writes,
so total time is roughly max(stage) + tail instead of their sum.
Memory is kept low with bounded queues and batched flushes.
"""

import asyncio
import gc
import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from coldcontext.config import Settings, get_settings
from coldcontext.fetch import crawl_docs, fetch_github_repo, SourceType
from coldcontext.index import chunk_document, create_embedder, create_chunker
from coldcontext.index.vector import VectorStore
from coldcontext.performance import (
    get_performance_config,
    get_chunk_executor,
    get_embed_executor,
    run_in_executor,
)
from coldcontext.store import (
    Library,
    Version,
    compute_chunk_hash,
    compute_content_hash,
    upsert_chunks,
)
from coldcontext.store.db import (
    locked_connection,
    check_database_integrity,
    repair_database,
)


@dataclass
class PipelineLibrary:
    """Library configuration for pipeline."""
    name: str
    source: str
    version: str
    url: Optional[str] = None
    repo: Optional[str] = None
    repo_ref: Optional[str] = None
    docs_path: Optional[str] = None
    source_type: Optional[SourceType] = None
    description: Optional[str] = None


@dataclass
class PipelineStats:
    """Statistics for pipeline execution."""
    fetch_time: float = 0.0
    parse_time: float = 0.0
    embed_time: float = 0.0
    store_time: float = 0.0
    total_documents: int = 0
    total_chunks: int = 0
    total_libraries: int = 0
    successful_libraries: int = 0
    failed_libraries: int = 0
    errors: List[str] = field(default_factory=list)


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
}


class StreamingPipeline:
    """Pipeline that processes libraries one at a time with overlapped stages."""

    def __init__(
        self,
        settings: Settings,
        max_concurrent_libraries: int = 1,
        max_queue_size: int = 50,
        max_memory_mb: int = 512,
    ):
        self.settings = settings
        self.max_concurrent_libraries = max_concurrent_libraries
        self.max_queue_size = max_queue_size
        self.max_memory_bytes = max_memory_mb * 1024 * 1024

        self.config = get_performance_config()
        self.vector_store = VectorStore(str(settings.lancedb_path))
        self.embedder = create_embedder(settings)
        self.chunker = create_chunker(settings, use_semantic=settings.semantic_chunking)

        self.stats = PipelineStats()

        # Executors
        self._chunk_executor = get_chunk_executor()
        self._embed_executor = get_embed_executor()

        # Batch sizes
        self.embed_batch_size = max(1, self.config.embed_batch_size)
        self.store_batch_size = 256

    async def run(self, libraries: List[PipelineLibrary]) -> PipelineStats:
        """Run pipeline for all libraries sequentially with checkpointing."""
        overall_start = time.time()
        self.stats = PipelineStats()

        print(f"Starting streaming pipeline for {len(libraries)} libraries...")

        for i, lib in enumerate(libraries):
            lib_start = time.time()
            print(f"\n[{i + 1}/{len(libraries)}] Processing {lib.name} ({lib.source}) v{lib.version}...")

            try:
                await self._process_library(lib)
                self.stats.successful_libraries += 1
                print(f"   Completed {lib.name} in {time.time() - lib_start:.1f}s")
            except Exception as e:
                self.stats.failed_libraries += 1
                self.stats.errors.append(f"{lib.name}: {e}")
                print(f"   Failed {lib.name}: {e}")

            # Lightweight integrity verification + auto-repair after each library
            try:
                if not check_database_integrity():
                    print("   Database integrity check failed, attempting repair...")
                    repair_database()
            except Exception as e:
                self.stats.errors.append(f"integrity: {e}")

            gc.collect()

        self.stats.total_libraries = len(libraries)
        print(f"\nPipeline complete in {time.time() - overall_start:.1f}s")
        print(f"   Successful: {self.stats.successful_libraries}, Failed: {self.stats.failed_libraries}")
        return self.stats

    async def _process_library(self, lib: PipelineLibrary):
        """Process one library with overlapped fetch/chunk/embed/store stages."""
        lib_docs = 0
        lib_chunks = 0
        lib_chunks_stored = 0
        lib_errors: List[str] = []

        # 1. Create/get library and version records
        with locked_connection() as conn:
            library = self._get_or_create_library_db_conn(conn, lib)
            version = self._get_or_create_version_db_conn(conn, library.id, lib.version)
        library_id = library.id
        version_id = version.id

        # 2. Determine source URL
        base_url = self._resolve_base_url(lib)
        if not base_url and not lib.repo:
            raise ValueError(f"Could not determine base URL for {lib.name}")

        # Queues between stages with backpressure
        docs_q: asyncio.Queue = asyncio.Queue(maxsize=16)
        chunks_q: asyncio.Queue = asyncio.Queue(maxsize=self.max_queue_size * 4)
        embedded_q: asyncio.Queue = asyncio.Queue(maxsize=self.max_queue_size * 4)

        timings = {"fetch": 0.0, "chunk": 0.0, "embed": 0.0, "store": 0.0}
        total_chunks = 0
        chunk_hashes: List[str] = []
        stored_chunk_ids: List[int] = []
        replace_vector_table = True
        embed_batch_size = self.embed_batch_size
        store_batch_size = self.store_batch_size

        # === STAGE 1: FETCH (producer) ===
        async def fetch_producer():
            nonlocal lib_docs, timings
            t0 = time.time()
            try:
                is_github = isinstance(lib.source_type, SourceType) and lib.source_type == SourceType.GITHUB or (lib.source == "github" and lib.repo)
                if is_github and lib.repo:
                    owner, repo = lib.repo.split("/", 1) if "/" in lib.repo else (lib.repo, "")
                    ref = lib.repo_ref or lib.version or "main"
                    paths = [lib.docs_path] if lib.docs_path and lib.docs_path != "." else None
                    docs = await asyncio.to_thread(
                        lambda: asyncio.run(fetch_github_repo(owner, repo, ref, paths))
                    )
                    for doc in docs:
                        item = {
                            "url": doc.url,
                            "title": doc.title,
                            "markdown": doc.markdown,
                            "language": doc.language,
                            "source_type": "github",
                        }
                        await docs_q.put(item)
                        lib_docs += 1
                else:
                    async for result in crawl_docs(base_url, max_pages=200):
                        if result.document:
                            item = {
                                "url": result.url,
                                "title": result.document.title,
                                "markdown": result.document.markdown,
                                "language": result.document.language,
                                "source_type": "html_crawl",
                            }
                            await docs_q.put(item)
                            lib_docs += 1
            except Exception as e:
                lib_errors.append(f"fetch: {e}")
            finally:
                timings["fetch"] = time.time() - t0
                await docs_q.put(None)

        # === STAGE 2: CHUNK ===
        async def chunk_consumer():
            nonlocal total_chunks, timings
            idx = 0
            t0 = time.time()
            try:
                while True:
                    doc = await docs_q.get()
                    if doc is None:
                        break
                    try:
                        chunks = await run_in_executor(
                            chunk_document, doc["markdown"], self.chunker,
                            executor=self._chunk_executor,
                        )
                        for chunk in chunks:
                            h = compute_chunk_hash(chunk.text)
                            chunk_hashes.append(h)
                            await chunks_q.put({
                                "chunk_idx": idx,
                                "url": doc["url"],
                                "title": doc["title"] or f"Section {idx}",
                                "language": doc["language"],
                                "text": chunk.text,
                                "content_hash": h,
                                "token_count": getattr(chunk, "token_count", 0),
                            })
                            idx += 1
                    except Exception as e:
                        lib_errors.append(f"chunk: {e}")
            finally:
                total_chunks = idx
                timings["chunk"] = time.time() - t0
                await chunks_q.put(None)

        # === STAGE 3: EMBED ===
        async def embed_consumer():
            nonlocal timings
            batch: List[dict] = []
            t0 = time.time()

            async def flush_batch(items: List[dict]):
                texts = [it["text"] for it in items]
                try:
                    vectors = await run_in_executor(
                        self.embedder.embed, texts,
                        executor=self._embed_executor,
                    )
                except Exception as e:
                    lib_errors.append(f"embed: {e}")
                    return
                for it, vec in zip(items, vectors):
                    it["vector"] = vec.tolist() if hasattr(vec, "tolist") else vec
                    await embedded_q.put(it)

            try:
                while True:
                    item = await chunks_q.get()
                    if item is None:
                        break
                    batch.append(item)
                    if len(batch) >= embed_batch_size:
                        await flush_batch(batch)
                        batch = []
                if batch:
                    await flush_batch(batch)
            finally:
                timings["embed"] = time.time() - t0
                await embedded_q.put(None)

        # === STAGE 4: STORE ===
        async def store_consumer():
            nonlocal lib_chunks_stored, timings, replace_vector_table
            batch: List[dict] = []
            t0 = time.time()

            try:
                while True:
                    item = await embedded_q.get()
                    if item is None:
                        break
                    batch.append(item)
                    if len(batch) >= store_batch_size:
                        await self._flush_batch(
                            batch, library_id, version_id,
                            replace=replace_vector_table,
                            chunk_hashes=chunk_hashes,
                            stored_chunk_ids=stored_chunk_ids,
                        )
                        replace_vector_table = False
                        lib_chunks_stored += len(batch)
                        batch = []
                if batch:
                    await self._flush_batch(
                        batch, library_id, version_id,
                        replace=replace_vector_table,
                        chunk_hashes=chunk_hashes,
                        stored_chunk_ids=stored_chunk_ids,
                    )
                    replace_vector_table = False
                    lib_chunks_stored += len(batch)
            except Exception as e:
                lib_errors.append(f"store: {e}")
            finally:
                timings["store"] = time.time() - t0

        # Run all stages concurrently
        tasks = [
            asyncio.create_task(fetch_producer()),
            asyncio.create_task(chunk_consumer()),
            asyncio.create_task(embed_consumer()),
            asyncio.create_task(store_consumer()),
        ]
        try:
            await asyncio.gather(*tasks)
        except Exception:
            for t in tasks:
                if not t.done():
                    t.cancel()
            raise

        # Finalize: stale chunk cleanup, content hash, vector optimize
        if total_chunks > 0 and stored_chunk_ids:
            t0 = time.time()
            content_hash = compute_content_hash(chunk_hashes)
            with locked_connection() as conn:
                conn.execute(
                    "DELETE FROM chunks WHERE version_id = ? AND chunk_index >= ?",
                    (version_id, total_chunks),
                )
                conn.execute(
                    "UPDATE versions SET content_hash = ? WHERE id = ?",
                    (content_hash, version_id),
                )
            await asyncio.to_thread(self.vector_store.optimize_version, library_id, version_id)
            timings["store"] += time.time() - t0

        # Aggregate stats (stage times overlap, report both total and stage times)
        self.stats.total_documents += lib_docs
        self.stats.total_chunks += lib_chunks_stored
        self.stats.fetch_time += timings["fetch"]
        self.stats.parse_time += timings["chunk"]
        self.stats.embed_time += timings["embed"]
        self.stats.store_time += timings["store"]

        for err in lib_errors:
            self.stats.errors.append(f"{lib.name}: {err}")
        if lib_errors:
            print(f"   Warning: {len(lib_errors)} errors during processing")

        print(
            f"   docs={lib_docs} chunks={lib_chunks_stored} "
            f"(fetch={timings['fetch']:.1f}s chunk={timings['chunk']:.1f}s "
            f"embed={timings['embed']:.1f}s store={timings['store']:.1f}s)"
        )

    async def _flush_batch(
        self,
        batch: List[dict],
        library_id: int,
        version_id: int,
        replace: bool,
        chunk_hashes: List[str],
        stored_chunk_ids: List[int],
    ) -> None:
        """Write a batch of embedded chunks to SQLite and LanceDB."""
        if not batch:
            return

        chunk_data = [
            {
                "chunk_index": item["chunk_idx"],
                "title": item["title"],
                "text": item["text"],
                "source_url": item["url"],
                "language": item["language"],
                "token_count": item.get("token_count", 0),
            }
            for item in batch
        ]

        # SQLite upsert in a single locked transaction
        with locked_connection() as conn:
            chunk_ids = upsert_chunks(version_id, chunk_data)

        stored_chunk_ids.extend(chunk_ids)

        # LanceDB append (optionally clearing the version table on first write)
        vectors = np.array([item["vector"] for item in batch], dtype=np.float32)
        texts = [item["text"] for item in batch]
        indices = [item["chunk_idx"] for item in batch]
        await asyncio.to_thread(
            self.vector_store.append_chunks,
            library_id,
            version_id,
            chunk_ids,
            indices,
            vectors,
            texts,
            replace,
        )

    def _resolve_base_url(self, lib: PipelineLibrary) -> Optional[str]:
        if lib.url:
            return lib.url
        return DOC_URLS.get(lib.name.lower(), lib.name if lib.name.startswith("http") else None)

    def _get_or_create_library_db_conn(self, conn, lib: PipelineLibrary) -> Library:
        source_type = lib.source_type or SourceType.DOCS
        if not isinstance(source_type, SourceType):
            try:
                source_type = SourceType(source_type)
            except ValueError:
                source_type = SourceType.DOCS
        source_value = source_type.value
        base_url = lib.url or (f"github.com/{lib.repo}" if lib.repo else lib.name)

        row = conn.execute(
            "SELECT * FROM libraries WHERE name = ? AND source_type = ?",
            (lib.name, source_value),
        ).fetchone()
        if row:
            return Library(**dict(row))

        row = conn.execute(
            "SELECT * FROM libraries WHERE source_url = ?",
            (base_url,),
        ).fetchone()
        if row:
            return Library(**dict(row))

        repo_owner = repo_name = None
        if lib.repo and "/" in lib.repo:
            repo_owner, repo_name = lib.repo.split("/", 1)

        cursor = conn.execute(
            """
            INSERT INTO libraries (name, source_type, source_url, repo_owner, repo_name, description)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (lib.name, source_value, base_url, repo_owner, repo_name, lib.description),
        )
        library_id = cursor.lastrowid
        return Library(
            id=library_id,
            name=lib.name,
            source_type=source_value,
            source_url=base_url,
            repo_owner=repo_owner,
            repo_name=repo_name,
            description=lib.description,
            created_at="",
            updated_at="",
        )

    def _get_or_create_version_db_conn(self, conn, library_id: int, version: str, source_url: Optional[str] = None) -> Version:
        row = conn.execute(
            "SELECT * FROM versions WHERE library_id = ? AND version = ?",
            (library_id, version),
        ).fetchone()
        if row:
            existing = Version(**dict(row))
            conn.execute("UPDATE versions SET is_latest = FALSE WHERE library_id = ?", (library_id,))
            conn.execute("UPDATE versions SET is_latest = TRUE WHERE id = ?", (existing.id,))
            return existing

        conn.execute("UPDATE versions SET is_latest = FALSE WHERE library_id = ?", (library_id,))
        cursor = conn.execute(
            "INSERT INTO versions (library_id, version, source_url, is_latest) VALUES (?, ?, ?, ?)",
            (library_id, version, source_url, True),
        )
        version_id = cursor.lastrowid
        return Version(
            id=version_id,
            library_id=library_id,
            version=version,
            source_url=source_url,
            content_hash=None,
            fetched_at="",
            is_latest=True,
        )
