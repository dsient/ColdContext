"""Phase-based pipeline for high-performance pre-installation.

Pipeline stages:
1. FETCH: Fetch all content in parallel (streaming, high concurrency)
2. PARSE: Parse, chunk, and verify content
3. EMBED: Generate embeddings in batches
4. STORE: Batch write to SQLite and LanceDB
"""

import asyncio
import gc
import hashlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Set

from coldcontext.config import Settings, get_settings
from coldcontext.fetch import CrawlResult, Document, crawl_docs, fetch_github_repo
from coldcontext.index import chunk_document, create_embedder
from coldcontext.performance import get_performance_config, get_chunk_executor, get_embed_executor, run_in_executor
from coldcontext.service import ColdContextService
from coldcontext.store import (
    Library,
    Version,
    SourceType,
    compute_chunk_hash,
    compute_content_hash,
    create_library,
    create_version,
    delete_chunks_not_in,
    delete_version,
    get_library_by_name,
    get_library_by_source_url,
    get_version_by_library,
    list_versions,
    set_latest_version,
    update_version_hash,
    upsert_chunks,
    upsert_crawl_state,
)
from coldcontext.store.db import locked_connection, long_lived_connection
from coldcontext.index.vector import VectorStore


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
class FetchedDocument:
    """A fetched document with metadata."""
    library_name: str
    version: str
    url: str
    title: Optional[str]
    markdown: str
    language: Optional[str]
    source_type: SourceType
    content_hash: str


@dataclass
class ChunkedDocument:
    """A document chunked into pieces."""
    library_name: str
    version: str
    url: str
    source_type: SourceType
    title: Optional[str]
    language: Optional[str]
    chunks: List[str]
    chunk_indices: List[int]
    content_hashes: List[str]


@dataclass
class EmbeddedChunks:
    """Chunks with embeddings."""
    library_name: str
    version: str
    chunks: List[str]
    vectors: List[List[float]]
    titles: List[str]
    source_urls: List[str]
    languages: List[str]
    token_counts: List[int]
    chunk_indices: List[int]
    content_hashes: List[str]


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
    errors: List[str] = field(default_factory=list)


class PipelinePhase1Fetch:
    """Phase 1: Fetch all documentation content in parallel."""

    def __init__(self, settings: Settings, max_concurrent: int = 5):
        self.settings = settings
        self.max_concurrent = max_concurrent
        self.config = get_performance_config()

    async def fetch_library(self, lib: PipelineLibrary) -> List[FetchedDocument]:
        """Fetch all documents for a single library."""
        documents = []

        if lib.source_type == SourceType.GITHUB or (lib.source == "github" and lib.repo):
            # GitHub source
            if lib.repo:
                owner, repo = lib.repo.split("/", 1) if "/" in lib.repo else (lib.repo, "")
                ref = lib.repo_ref or lib.version or "main"
                docs = await fetch_github_repo(owner, repo, ref)
                for doc in docs:
                    content_hash = hashlib.sha256(doc.markdown.encode()).hexdigest()[:32]
                    documents.append(FetchedDocument(
                        library_name=lib.name,
                        version=lib.version,
                        url=doc.url,
                        title=doc.title,
                        markdown=doc.markdown,
                        language=doc.language,
                        source_type=SourceType.GITHUB,
                        content_hash=content_hash,
                    ))
        else:
            # HTML crawl
            base_url = lib.url
            if not base_url:
                # Try to get from known URLs
                from coldcontext.service import ColdContextService
                service = ColdContextService(self.settings)
                base_url = service._get_known_doc_url(lib.name) or lib.name

            # Use crawl_docs with streaming
            async for result in crawl_docs(base_url, max_pages=200):
                if result.document:
                    content_hash = hashlib.sha256(result.document.markdown.encode()).hexdigest()[:32]
                    documents.append(FetchedDocument(
                        library_name=lib.name,
                        version=lib.version,
                        url=result.url,
                        title=result.document.title,
                        markdown=result.document.markdown,
                        language=result.document.language,
                        source_type=SourceType.HTML_CRAWL,
                        content_hash=content_hash,
                    ))

        return documents

    async def fetch_all(self, libraries: List[PipelineLibrary]) -> Dict[str, List[FetchedDocument]]:
        """Fetch all libraries in parallel with semaphore."""
        semaphore = asyncio.Semaphore(self.max_concurrent)

        async def fetch_with_semaphore(lib: PipelineLibrary):
            async with semaphore:
                return lib.name, await self.fetch_library(lib)

        tasks = [fetch_with_semaphore(lib) for lib in libraries]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        output = {}
        for result in results:
            if isinstance(result, Exception):
                print(f"Fetch error: {result}")
            else:
                name, docs = result
                output[name] = docs

        return output


class PipelinePhase2Parse:
    """Phase 2: Parse, chunk, and verify content."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.config = get_performance_config()

    def chunk_documents(self, fetched_docs: List[FetchedDocument]) -> List[ChunkedDocument]:
        """Chunk all documents in parallel."""
        all_chunked = []

        def chunk_single(doc: FetchedDocument) -> ChunkedDocument:
            use_semantic = self.settings.semantic_chunking
            chunks = chunk_document(doc.markdown, use_semantic=use_semantic)

            chunk_texts = []
            chunk_indices = []
            content_hashes = []

            for idx, chunk in enumerate(chunks):
                chunk_texts.append(chunk.text)
                chunk_indices.append(idx)
                content_hashes.append(compute_chunk_hash(chunk.text))

            return ChunkedDocument(
                library_name=doc.library_name,
                version=doc.version,
                url=doc.url,
                source_type=doc.source_type,
                title=doc.title,
                language=doc.language,
                chunks=chunk_texts,
                chunk_indices=chunk_indices,
                content_hashes=content_hashes,
            )

        # Process in thread pool for CPU-bound chunking
        with ThreadPoolExecutor(max_workers=self.config.max_chunk_workers) as executor:
            futures = [executor.submit(chunk_single, doc) for doc in fetched_docs]
            all_chunked = [f.result() for f in futures]

        return all_chunked


class PipelinePhase3Embed:
    """Phase 3: Generate embeddings in batches."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.config = get_performance_config()
        self.embedder = create_embedder(settings)

    async def embed_chunks(self, chunked_docs: List[ChunkedDocument]) -> List[EmbeddedChunks]:
        """Embed all chunks in parallel batches."""
        all_embedded = []

        for chunked in chunked_docs:
            if not chunked.chunks:
                continue

            # Embed in batches
            texts = chunked.chunks
            batch_size = self.config.embed_batch_size
            batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]

            # Embed batches in parallel
            async def embed_batch(batch):
                return await run_in_executor(
                    self.embedder.embed, batch,
                    executor=get_embed_executor()
                )

            batch_results = await asyncio.gather(*[embed_batch(b) for b in batches])

            # Flatten vectors
            all_vectors = []
            for batch_vectors in batch_results:
                all_vectors.extend(batch_vectors)

            all_embedded.append(EmbeddedChunks(
                library_name=chunked.library_name,
                version=chunked.version,
                chunks=chunked.chunks,
                vectors=all_vectors,
                titles=[chunked.title] * len(chunked.chunks),
                source_urls=[chunked.url] * len(chunked.chunks),
                languages=[chunked.language] * len(chunked.chunks),
                token_counts=[0] * len(chunked.chunks),  # Will be filled later
                chunk_indices=chunked.chunk_indices,
                content_hashes=chunked.content_hashes,
            ))

        return all_embedded


class PipelinePhase4Store:
    """Phase 4: Batch write to SQLite and LanceDB."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.vector_store = VectorStore(str(settings.lancedb_path))

    def store_all(self, embedded_docs: List[EmbeddedChunks], libraries: List[PipelineLibrary]) -> PipelineStats:
        """Store all embedded chunks to database."""
        stats = PipelineStats()
        start_time = time.time()

        # Create library/version records first
        with long_lived_connection() as conn:
            for lib_config in libraries:
                # Find embedded docs for this library
                lib_embedded = [e for e in embedded_docs if e.library_name == lib_config.name]
                if not lib_embedded:
                    continue

                # Get or create library
                lib = self._get_or_create_library_db(conn, lib_config)
                ver = self._get_or_create_version_db(conn, lib.id, lib_config.version)

                # Collect all chunks for this library
                all_chunk_data = []
                all_vectors = []
                all_texts = []
                all_chunk_ids = []

                for embedded in lib_embedded:
                    for i, (chunk, vector, title, source_url, lang, content_hash, chunk_idx) in enumerate(zip(
                        embedded.chunks, embedded.vectors, embedded.titles,
                        embedded.source_urls, embedded.languages, embedded.content_hashes,
                        embedded.chunk_indices
                    )):
                        all_chunk_data.append({
                            "chunk_index": chunk_idx,
                            "title": title,
                            "text": chunk,
                            "source_url": source_url,
                            "language": lang,
                            "token_count": 0,
                        })
                        all_vectors.append(vector)
                        all_texts.append(chunk)

                    if not all_chunk_data:
                        continue

                    # Upsert to SQLite
                    chunk_ids = upsert_chunks(ver.id, all_chunk_data)

                    # Compute content hash
                    chunk_hashes = [compute_chunk_hash(text) for text in all_texts]
                    content_hash = compute_content_hash(chunk_hashes)
                    update_version_hash(ver.id, content_hash)

                    # Upsert to LanceDB
                    if len(chunk_ids) > 1000:
                        self.vector_store.upsert_chunks_batch(
                            library_id=lib.id,
                            version_id=ver.id,
                            chunk_ids=chunk_ids,
                            chunk_indices=list(range(len(chunk_ids))),
                            vectors=np.array(all_vectors),
                            texts=all_texts,
                            batch_size=1000,
                        )
                    else:
                        self.vector_store.upsert_chunks(
                            library_id=lib.id,
                            version_id=ver.id,
                            chunk_ids=chunk_ids,
                            chunk_indices=list(range(len(chunk_ids))),
                            vectors=np.array(all_vectors),
                            texts=all_texts,
                        )

                    stats.total_chunks += len(chunk_ids)

        stats.store_time = time.time() - start_time
        stats.total_libraries = len(libraries)
        return stats

    def _get_or_create_library_db(self, conn, lib_config: PipelineLibrary) -> Library:
        source_type = lib_config.source_type or SourceType.DOCS
        base_url = lib_config.url or lib_config.name

        row = conn.execute(
            "SELECT * FROM libraries WHERE name = ? AND source_type = ?",
            (lib_config.name, source_type.value),
        ).fetchone()
        if row:
            return Library(**dict(row))

        row = conn.execute(
            "SELECT * FROM libraries WHERE source_url = ?",
            (base_url,),
        ).fetchone()
        if row:
            return Library(**dict(row))

        cursor = conn.execute(
            """
            INSERT INTO libraries (name, source_type, source_url, repo_owner, repo_name, description)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (lib_config.name, source_type.value, base_url, None, None, lib_config.description),
        )
        library_id = cursor.lastrowid
        return Library(
            id=library_id,
            name=lib_config.name,
            source_type=source_type.value,
            source_url=base_url,
            repo_owner=None,
            repo_name=None,
            description=lib_config.description,
            created_at="",
            updated_at="",
        )

    def _get_or_create_version_db(self, conn, library_id: int, version: str) -> Version:
        row = conn.execute(
            "SELECT * FROM versions WHERE library_id = ? AND version = ?",
            (library_id, version),
        ).fetchone()
        if row:
            existing = Version(**dict(row))
            conn.execute(
                "UPDATE versions SET is_latest = FALSE WHERE library_id = ?",
                (library_id,),
            )
            conn.execute(
                "UPDATE versions SET is_latest = TRUE WHERE id = ?",
                (existing.id,),
            )
            return existing

        conn.execute(
            "UPDATE versions SET is_latest = FALSE WHERE library_id = ?",
            (library_id,),
        )

        cursor = conn.execute(
            """
            INSERT INTO versions (library_id, version, is_latest)
            VALUES (?, ?, ?)
            """,
            (library_id, version, True),
        )
        version_id = cursor.lastrowid
        return Version(
            id=version_id,
            library_id=library_id,
            version=version,
            source_url=None,
            content_hash=None,
            fetched_at="",
            is_latest=True,
        )


class Pipeline:
    """Main pipeline orchestrator."""

    def __init__(self, settings: Settings, max_concurrent: int = 3):
        self.settings = settings
        self.max_concurrent = max_concurrent
        self.config = get_performance_config()
        
        # Initialize phases
        self.phase1 = PipelinePhase1Fetch(settings, max_concurrent)
        self.phase2 = PipelinePhase2Parse(settings)
        self.phase3 = PipelinePhase3Embed(settings)
        self.phase4 = PipelinePhase4Store(settings)

    async def run(self, libraries: List[PipelineLibrary]) -> PipelineStats:
        """Run the complete pipeline."""
        overall_start = time.time()
        stats = PipelineStats()

        print(f"🚀 Starting pipeline for {len(libraries)} libraries...")

        # Phase 1: Fetch
        print("📥 Phase 1: Fetching content...")
        fetch_start = time.time()
        fetched = await self.phase1.fetch_all(libraries)
        stats.fetch_time = time.time() - fetch_start
        total_docs = sum(len(docs) for docs in fetched.values())
        stats.total_documents = total_docs
        print(f"   Fetched {total_docs} documents from {len(fetched)} libraries in {stats.fetch_time:.1f}s")

        # Force GC after fetch
        gc.collect()

        # Phase 2: Parse
        print("📝 Phase 2: Parsing and chunking...")
        parse_start = time.time()
        all_fetched = []
        for docs in fetched.values():
            all_fetched.extend(docs)
        
        chunked = self.phase2.chunk_documents(all_fetched)
        stats.parse_time = time.time() - parse_start
        stats.total_chunks = sum(len(c.chunks) for c in chunked)
        print(f"   Chunked into {stats.total_chunks} chunks in {stats.parse_time:.1f}s")

        # Force GC after parse
        gc.collect()

        # Phase 3: Embed
        print("🧠 Phase 3: Generating embeddings...")
        embed_start = time.time()
        embedded = await self.phase3.embed_chunks(chunked)
        stats.embed_time = time.time() - embed_start
        print(f"   Generated embeddings in {stats.embed_time:.1f}s")

        # Force GC after embed
        gc.collect()

        # Phase 4: Store
        print("💾 Phase 4: Storing to database...")
        store_start = time.time()
        store_stats = self.phase4.store_all(embedded, libraries)
        stats.store_time = time.time() - store_start
        stats.total_libraries = store_stats.total_libraries
        print(f"   Stored {store_stats.total_chunks} chunks for {store_stats.total_libraries} libraries in {stats.store_time:.1f}s")

        # Force GC after store
        gc.collect()

        print(f"✅ Pipeline complete in {time.time() - overall_start:.1f}s")
        return stats


# Import missing modules
import numpy as np
from concurrent.futures import ThreadPoolExecutor

# Add helper method to service
def get_known_doc_url(self, name: str) -> Optional[str]:
    """Get known documentation URL for a library."""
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
    return DOC_URLS.get(name.lower(), None)


# Monkey-patch the service
from coldcontext.service import ColdContextService
ColdContextService._get_known_doc_url = get_known_doc_url


async def run_pipeline(
    libraries: List[PipelineLibrary],
    settings: Optional[Settings] = None,
    max_concurrent: int = 3,
) -> PipelineStats:
    """Run the complete pipeline for a list of libraries."""
    settings = settings or get_settings()
    pipeline = Pipeline(settings, max_concurrent)
    return await pipeline.run(libraries)