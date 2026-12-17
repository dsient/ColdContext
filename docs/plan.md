# ColdContext Implementation Plan

## Project Overview

**ColdContext** is an offline variant of Context7 — a local documentation retrieval system for AI coding agents. It fetches, indexes, and serves documentation from multiple sources (Context7-compatible, GitHub repos, docs sites, custom sources) using a hybrid vector + lexical search with reranking, exposed via CLI and MCP server.

---

## Architecture

```
ColdContext
├── cli.py              # Click/Rich-Click subcommands (update, find, get, list, mcp)
├── mcp_server.py       # FastMCP tools (resolve_library_id, query_docs, search_docs)
├── service.py          # Core service: update(), find(), get(), list_sources()
├── fetch/              # HTTP fetching, HTML→Markdown, source detection
│   ├── __init__.py
│   ├── http.py         # httpx client with retries, caching
│   ├── markdown.py     # trafilatura + markdownify + selectolax
│   ├── sources.py      # Source detection (Context7, GitHub, llms.txt, sitemaps)
│   └── crawl.py        # Recursive crawling with politeness
├── index/              # Chunking, embedding, LanceDB vector store
│   ├── __init__.py
│   ├── chunk.py        # Chonkie semantic chunking
│   ├── embed.py        # FastEmbed local embeddings
│   ├── vector.py       # LanceDB table management, hybrid search
│   └── rerank.py       # FlashRank cross-encoder reranking
├── store/              # SQLite metadata + FTS5
│   ├── __init__.py
│   ├── schema.sql      # DDL for libraries, versions, chunks, sources
│   ├── db.py           # SQLite connection, WAL, filelock
│   ├── library.py      # Library/version CRUD
│   └── chunk.py        # Chunk metadata + FTS5 operations
└── config.py           # Pydantic-settings + platformdirs
```

---

## Data Model (SQLite + LanceDB)

### SQLite Tables (Metadata + FTS5)

```sql
-- Libraries tracked
CREATE TABLE libraries (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,              -- e.g., "react", "fastapi"
    source_type TEXT NOT NULL,       -- "context7", "github", "docs", "custom"
    source_url TEXT NOT NULL,        -- canonical URL or repo
    repo_owner TEXT,                 -- for GitHub sources
    repo_name TEXT,                  -- for GitHub sources
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(name, source_type, source_url)
);

-- Versions per library
CREATE TABLE versions (
    id INTEGER PRIMARY KEY,
    library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    version TEXT NOT NULL,           -- e.g., "18.2.0", "latest", "main"
    source_url TEXT,                 -- version-specific URL
    content_hash TEXT,               -- hash of all chunks for delta detection
    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_latest BOOLEAN DEFAULT FALSE,
    UNIQUE(library_id, version)
);

-- Document chunks (metadata only; vectors in LanceDB)
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    version_id INTEGER NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    title TEXT,                      -- section title from heading
    content_hash TEXT NOT NULL,      -- SHA256 of chunk text
    source_url TEXT NOT NULL,        -- original page URL
    language TEXT,                   -- detected code language
    token_count INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(version_id, chunk_index)
);

-- FTS5 virtual table for lexical search
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    title,
    content,
    content=chunks,
    content_rowid=id,
    tokenize='porter unicode61'
);

-- Triggers to keep FTS in sync
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, title, content) VALUES (new.id, new.title, new.content);
END;
CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, title, content) VALUES ('delete', old.id, old.title, old.content);
END;
CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, title, content) VALUES ('delete', old.id, old.title, old.content);
    INSERT INTO chunks_fts(rowid, title, content) VALUES (new.id, new.title, new.content);
END;

-- Crawl/sync state for incremental updates
CREATE TABLE crawl_state (
    id INTEGER PRIMARY KEY,
    library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    version_id INTEGER NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
    url TEXT NOT NULL,
    status_code INTEGER,
    content_hash TEXT,
    last_crawled TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(version_id, url)
);
```

### LanceDB Schema (Vectors)

```python
# Table: vectors_{library_id}_{version_id}
# Or single table with library_id, version_id columns
class VectorRecord(LanceModel):
    id: int                          # matches chunks.id
    library_id: int
    version_id: int
    chunk_index: int
    vector: Vector(384)              # FastEmbed default: all-MiniLM-L6-v2 (384 dims)
    text: str = embeddings.SourceField()  # for FTS index
```

---

## Core Components Detail

### 1. Config (`config.py`)

```python
class Settings(BaseSettings):
    # Storage
    data_dir: Path = platformdirs.user_data_dir("coldcontext")
    db_path: Path = data_dir / "coldcontext.db"
    lancedb_path: Path = data_dir / "lancedb"
    
    # Fetching
    http_timeout: float = 30.0
    max_retries: int = 3
    crawl_delay: float = 1.0
    respect_robots_txt: bool = True
    user_agent: str = "ColdContext/0.1.0 (+https://github.com/DSiENT/ColdContext)"
    
    # Chunking
    chunk_size: int = 512
    chunk_threshold: float = 0.7
    similarity_window: int = 3
    
    # Embedding
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_batch_size: int = 32
    
    # Search
    vector_limit: int = 50
    fts_limit: int = 50
    rerank_limit: int = 10
    rerank_model: str = "ms-marco-TinyBERT-L-2-v2"  # FlashRank default (~4MB)
    
    # MCP
    mcp_transport: Literal["stdio", "http"] = "stdio"
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 9000
    
    model_config = SettingsConfigDict(
        env_prefix="COLDCONTEXT_",
        env_file=".env",
        extra="ignore"
    )
```

### 2. Fetch Module (`fetch/`)

**Source Detection Priority:**
1. **Context7** — Check if library exists in Context7 index (via API or local mirror)
2. **GitHub** — "Edit this page" link → clone repo, use source Markdown
3. **llms.txt** — Check for `/llms.txt` or `/llms-full.txt` (structured docs index)
4. **Sitemap** — Parse `sitemap.xml` for URL discovery
5. **HTML Crawl** — Fallback: recursive crawl with trafilatura extraction

**Key Functions:**
```python
# fetch/sources.py
async def detect_source(url: str) -> SourceType:
    """Detect best source strategy for a URL."""
    
async def fetch_context7_library(lib_id: str, version: str) -> List[Document]:
    """Fetch from Context7 API (requires API key)."""
    
async def fetch_github_repo(owner: str, repo: str, ref: str) -> List[Document]:
    """Clone shallow, read Markdown files."""
    
async def fetch_llms_txt(base_url: str) -> List[Document]:
    """Parse llms.txt for structured URLs."""
    
async def fetch_sitemap(url: str) -> List[str]:
    """Extract URLs from sitemap.xml."""

# fetch/crawl.py
async def crawl_docs(
    start_url: str,
    max_pages: int = 1000,
    same_domain: bool = True,
    delay: float = 1.0
) -> AsyncIterator[Document]:
    """Polite recursive crawl with robots.txt respect."""

# fetch/markdown.py
def html_to_markdown(html: str, url: str) -> str:
    """Extract main content, convert to clean markdown."""
    # 1. selectolax: remove nav, footer, aside, script, style
    # 2. trafilatura: extract main content
    # 3. markdownify: convert to markdown
```

### 3. Index Module (`index/`)

**Chunking (`chunk.py`):**
```python
from chonkie import SemanticChunker

def create_chunker(settings: Settings) -> SemanticChunker:
    return SemanticChunker(
        embedding_model=settings.embed_model,
        threshold=settings.chunk_threshold,
        chunk_size=settings.chunk_size,
        similarity_window=settings.similarity_window,
        skip_window=1,  # merge non-consecutive similar content
    )

def chunk_document(doc: Document, chunker: SemanticChunker) -> List[Chunk]:
    """Return list of Chunk(text, start_index, end_index, token_count)."""
```

**Embedding (`embed.py`):**
```python
from fastembed import TextEmbedding

class Embedder:
    def __init__(self, model_name: str, batch_size: int = 32):
        self.model = TextEmbedding(model_name=model_name)
        self.batch_size = batch_size
    
    def embed(self, texts: List[str]) -> np.ndarray:
        return np.array(list(self.model.embed(texts, batch_size=self.batch_size)))
```

**Vector Store (`vector.py`):**
```python
import lancedb
from lancedb.rerankers import RRFReranker

class VectorStore:
    def __init__(self, db_path: Path):
        self.db = lancedb.connect(str(db_path))
        self.reranker = RRFReranker()
    
    def get_table(self, library_id: int, version_id: int) -> lancedb.Table:
        name = f"vectors_{library_id}_{version_id}"
        if name not in self.db.table_names():
            self.db.create_table(name, schema=VectorRecord)
        return self.db.open_table(name)
    
    def upsert_chunks(self, table: lancedb.Table, chunks: List[Chunk], vectors: np.ndarray):
        data = [
            {"id": c.id, "library_id": lib_id, "version_id": ver_id, 
             "chunk_index": c.chunk_index, "vector": v.tolist(), "text": c.text}
            for c, v in zip(chunks, vectors)
        ]
        table.add(data)
        table.create_index("text", config=lancedb.FTS())  # FTS for hybrid
    
    def hybrid_search(
        self,
        table: lancedb.Table,
        query: str,
        query_vector: np.ndarray,
        limit: int = 10,
        prefilter: Optional[str] = None
    ) -> List[Dict]:
        """Hybrid vector + FTS with RRF reranking."""
        results = (
            table.search(query_type="hybrid")
            .vector(query_vector.tolist())
            .text(query)
            .rerank(self.reranker)
            .limit(limit)
            .to_list()
        )
        return results
```

**Reranking (`rerank.py`):**
```python
from flashrank import Ranker, RerankRequest

class Reranker:
    def __init__(self, model_name: str = "ms-marco-TinyBERT-L-2-v2", max_length: int = 128):
        self.ranker = Ranker(model_name=model_name, max_length=max_length)
    
    def rerank(self, query: str, passages: List[Dict], top_k: int = 10) -> List[Dict]:
        request = RerankRequest(
            query=query,
            passages=[{"id": p["id"], "text": p["text"], "meta": p.get("meta", {})} for p in passages]
        )
        results = self.ranker.rerank(request)
        return results[:top_k]
```

### 4. Store Module (`store/`)

```python
# store/db.py
import sqlite3
import filelock

def get_connection(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    return conn

@contextmanager
def locked_db(db_path: Path):
    lock = filelock.FileLock(str(db_path) + ".lock", timeout=30)
    with lock:
        conn = get_connection(db_path)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

# store/library.py
def create_library(conn, name, source_type, source_url, **kwargs) -> int:
    ...

def get_library_by_name(conn, name, source_type) -> Optional[Row]:
    ...

def list_libraries(conn) -> List[Row]:
    ...

# store/version.py
def create_version(conn, library_id, version, source_url) -> int:
    ...

def get_version(conn, library_id, version) -> Optional[Row]:
    ...

def update_version_hash(conn, version_id, content_hash):
    ...

# store/chunk.py
def upsert_chunks(conn, version_id, chunks: List[Chunk]) -> List[int]:
    """Insert or update chunks, return chunk IDs."""
    ...

def delete_chunks_not_in(conn, version_id, keep_ids: List[int]):
    """Mark removed chunks (soft delete or hard delete)."""
    ...

def search_fts(conn, query: str, limit: int = 50) -> List[Row]:
    """SQLite FTS5 search returning chunk IDs and ranks."""
    ...

def get_chunks_by_ids(conn, ids: List[int]) -> List[Row]:
    ...
```

### 5. Service Layer (`service.py`)

```python
class ColdContextService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.chunker = create_chunker(settings)
        self.embedder = Embedder(settings.embed_model, settings.embed_batch_size)
        self.vector_store = VectorStore(settings.lancedb_path)
        self.reranker = Reranker(settings.rerank_model)
    
    # --- Public API ---
    
    async def update(
        self,
        library: str,
        source: Literal["context7", "github", "docs", "auto"] = "auto",
        version: str = "latest",
        force: bool = False
    ) -> UpdateResult:
        """Fetch, chunk, embed, and index a library version."""
        # 1. Resolve source & URL
        # 2. Fetch documents (with delta detection via content_hash)
        # 3. Chunk documents
        # 4. Embed chunks
        # 5. Upsert to SQLite + LanceDB
        # 6. Update version content_hash
    
    def find(
        self,
        query: str,
        library: Optional[str] = None,
        version: Optional[str] = None,
        top_k: int = 10
    ) -> List[SearchResult]:
        """Hybrid search across libraries/versions."""
        # 1. Determine target libraries/versions
        # 2. Embed query
        # 3. For each version: hybrid search (vector + FTS) → merge candidates
        # 4. Rerank merged candidates with FlashRank
        # 5. Return top_k with citations
    
    def get(
        self,
        library: str,
        version: Optional[str] = None,
        topic: Optional[str] = None,
        top_k: int = 5
    ) -> List[SearchResult]:
        """Get documentation for a specific library/version, optionally filtered by topic."""
        # Similar to find but scoped to one library
    
    def list_sources(self) -> List[LibraryInfo]:
        """List all indexed libraries with versions."""
    
    def list_versions(self, library: str) -> List[VersionInfo]:
        """List versions for a library."""
    
    def remove(self, library: str, version: Optional[str] = None) -> bool:
        """Remove a library or specific version."""
```

### 6. CLI (`cli.py`)

```python
import click
from rich.console import Console
from rich.table import Table

@click.group()
@click.option("--verbose", "-v", is_flag=True)
@click.pass_context
def cli(ctx, verbose):
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    ctx.obj["service"] = ColdContextService(Settings())

@cli.command()
@click.argument("library")
@click.option("--source", type=click.Choice(["auto", "context7", "github", "docs"]), default="auto")
@click.option("--version", default="latest")
@click.option("--force", is_flag=True, help="Force re-fetch even if unchanged")
@click.pass_context
def update(ctx, library, source, version, force):
    """Update/add a library's documentation."""
    result = ctx.obj["service"].update(library, source, version, force)
    console.print(f"[green]Updated {library}@{version}: {result.chunks_added} chunks added, {result.chunks_updated} updated, {result.chunks_removed} removed[/green]")

@cli.command()
@click.argument("query")
@click.option("--library", "-l", help="Limit to specific library")
@click.option("--version", "-v", help="Limit to specific version")
@click.option("--top-k", "-k", default=10)
@click.pass_context
def find(ctx, query, library, version, top_k):
    """Search across all indexed documentation."""
    results = ctx.obj["service"].find(query, library, version, top_k)
    for r in results:
        console.print(f"[bold]{r.library}@{r.version}[/bold] — {r.title}")
        console.print(f"  {r.source_url}")
        console.print(f"  {r.text[:200]}...")
        console.print()

@cli.command()
@click.argument("library")
@click.option("--version", "-v")
@click.option("--topic", "-t")
@click.option("--top-k", "-k", default=5)
@click.pass_context
def get(ctx, library, version, topic, top_k):
    """Get documentation for a specific library."""
    results = ctx.obj["service"].get(library, version, topic, top_k)
    for r in results:
        console.print(f"[bold]{r.title}[/bold] ({r.library}@{r.version})")
        console.print(r.text)
        console.print()

@cli.command()
@click.pass_context
def list(ctx):
    """List all indexed libraries and versions."""
    libs = ctx.obj["service"].list_sources()
    table = Table("Library", "Source", "Versions", "Updated")
    for lib in libs:
        table.add_row(lib.name, lib.source_type, ", ".join(lib.versions), lib.updated_at)
    console.print(table)

@cli.command()
@click.option("--transport", type=click.Choice(["stdio", "http"]), default="stdio")
@click.option("--host", default="127.0.0.1")
@click.option("--port", default=9000)
@click.pass_context
def mcp(ctx, transport, host, port):
    """Run MCP server."""
    from coldcontext.mcp_server import run_mcp
    run_mcp(transport, host, port)
```

### 7. MCP Server (`mcp_server.py`)

```python
from fastmcp import FastMCP
from coldcontext.service import ColdContextService
from coldcontext.config import Settings

mcp = FastMCP("ColdContext", instructions="""
ColdContext provides offline documentation lookup for coding agents.
Tools:
- resolve_library_id: Find a library by name and get its ID
- query_docs: Search documentation for a specific library and question
- search_docs: Search across all indexed libraries
""")

service = ColdContextService(Settings())

@mcp.tool
def resolve_library_id(library_name: str, query: str) -> List[LibraryMatch]:
    """Resolve a library name to ColdContext library IDs.
    
    Use this when the user mentions a library by name (e.g., "React", "FastAPI")
    and you need to find the exact library ID for query_docs.
    
    Args:
        library_name: Library name (e.g., "Next.js", "React", "Pydantic")
        query: What the user wants to do (helps rank matches)
    """
    return service.resolve_library(library_name, query)

@mcp.tool
def query_docs(library_id: str, query: str, language: Optional[str] = None, version: Optional[str] = None) -> List[DocResult]:
    """Fetch documentation for a specific library and question.
    
    Call resolve_library_id first unless the user provides a library ID.
    
    Args:
        library_id: Exact ColdContext library ID (e.g., "fastapi", "vercel/next.js")
        query: Specific question about the library
        language: Preferred programming language for code examples
        version: Version to query (e.g., "0.115.0", "latest")
    """
    return service.get(library_id, version, query, top_k=10)

@mcp.tool
def search_docs(query: str, top_k: int = 10) -> List[DocResult]:
    """Search across all indexed documentation libraries.
    
    Use for broad questions when you don't know which library.
    
    Args:
        query: Natural language question
        top_k: Number of results to return
    """
    return service.find(query, top_k=top_k)

def run_mcp(transport: str = "stdio", host: str = "127.0.0.1", port: int = 9000):
    if transport == "http":
        mcp.run(transport="http", host=host, port=port)
    else:
        mcp.run()
```

---

## Delta Update Strategy

1. **Content Hash per Chunk**: Each chunk stores SHA256 of its text
2. **Version Content Hash**: Aggregate hash of all chunk hashes (sorted)
3. **On Update**:
   - Fetch new documents
   - Chunk & compute hashes
   - Compare with stored chunks by `(source_url, chunk_index)`
   - **Unchanged**: Skip embedding/indexing
   - **Changed**: Update SQLite + LanceDB
   - **New**: Insert
   - **Missing**: Mark removed (soft delete in SQLite, hard delete from LanceDB)
4. **Crawl State**: Track `last_crawled` and `content_hash` per URL for incremental crawls

---

## Search Pipeline

```
Query
  │
  ├─► Embed query (FastEmbed) ──► Vector Search (LanceDB) ──┐
  │                                                         │
  └─► Lexical Query (SQLite FTS5) ──► FTS Search ──────────┤
                                                             ▼
                                              Merge Candidates (union, max 100)
                                                             │
                                              FlashRank Rerank (cross-encoder)
                                                             │
                                              Return Top-K with Citations
```

**Citation Format:**
```python
@dataclass
class SearchResult:
    library: str
    version: str
    title: str
    source_url: str
    text: str
    score: float
    language: Optional[str] = None
```

---

## Implementation Phases

### Phase 1: Foundation (Week 1)
- [ ] `config.py` — Pydantic settings with platformdirs
- [ ] `store/schema.sql` — SQLite DDL
- [ ] `store/db.py` — Connection + WAL + filelock
- [ ] `store/library.py`, `version.py`, `chunk.py` — CRUD operations
- [ ] Basic CLI structure with `list` command

### Phase 2: Fetching (Week 1-2)
- [ ] `fetch/http.py` — httpx client with retries, caching
- [ ] `fetch/markdown.py` — HTML→Markdown pipeline
- [ ] `fetch/sources.py` — Source detection (Context7, GitHub, llms.txt, sitemap)
- [ ] `fetch/crawl.py` — Polite recursive crawler
- [ ] `cli.py update` command with `--source auto`

### Phase 3: Indexing (Week 2)
- [ ] `index/chunk.py` — Chonkie SemanticChunker integration
- [ ] `index/embed.py` — FastEmbed wrapper
- [ ] `index/vector.py` — LanceDB table management, hybrid search
- [ ] `index/rerank.py` — FlashRank wrapper
- [ ] `service.py update()` — Full pipeline orchestration

### Phase 4: Search & Retrieval (Week 2-3)
- [ ] `service.py find()`, `get()`, `list_sources()`
- [ ] `cli.py find`, `get`, `list` commands
- [ ] Hybrid search merging + reranking
- [ ] Citation formatting

### Phase 5: MCP Server (Week 3)
- [ ] `mcp_server.py` — FastMCP tools
- [ ] `resolve_library_id`, `query_docs`, `search_docs`
- [ ] STDIO and HTTP transport support
- [ ] `cli.py mcp` command

### Phase 6: Polish & Testing (Week 3-4)
- [ ] Error handling & logging
- [ ] Integration tests
- [ ] Performance tuning (batch sizes, limits)
- [ ] Documentation & examples
- [ ] Packaging & distribution

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **LanceDB over sqlite-vec** | Built-in hybrid search (vector + FTS), RRF reranker, better performance at scale |
| **FastEmbed over sentence-transformers** | No PyTorch dependency, ONNX runtime, smaller, faster CPU inference |
| **Chonkie SemanticChunker** | Topic-coherent chunks, skip-window merging for distributed content |
| **FlashRank** | Ultra-light (~4MB), ONNX, no Torch, CPU-friendly cross-encoder |
| **SQLite WAL + filelock** | Safe concurrent access between CLI updates and MCP server reads |
| **Content hashes for delta** | Avoid re-embedding unchanged content; fast incremental updates |
| **Source priority: MD > llms.txt > sitemap > HTML** | Highest fidelity first; markdown preserves structure best |
| **Version-aware metadata** | Core Context7 behavior — return docs for the right version |

---

## Configuration Examples

```bash
# Environment variables
COLDCONTEXT_DATA_DIR=~/.coldcontext
COLDCONTEXT_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
COLDCONTEXT_RERANK_MODEL=ms-marco-MiniLM-L-12-v2
COLDCONTEXT_CRAWL_DELAY=2.0

# CLI Usage
coldcontext update fastapi --source docs --version 0.115.0
coldcontext update vercel/next.js --source context7 --version 15.4.0
coldcontext update pydantic --source github --version main
coldcontext find "how to configure CORS in FastAPI"
coldcontext get fastapi --version 0.115.0 --topic cors
coldcontext mcp --transport http --port 9000
```

---

## Dependencies Summary

| Category | Packages |
|----------|----------|
| **CLI** | click, rich-click, rich |
| **Config** | pydantic-settings, platformdirs |
| **Fetch** | httpx, trafilatura, markdownify, selectolax, playwright, ultimate-sitemap-parser, tenacity |
| **Chunk** | chonkie[semantic] |
| **Embed** | fastembed |
| **Vector** | lancedb |
| **Rerank** | flashrank |
| **Store** | sqlite-vec (optional), filelock |
| **MCP** | fastmcp, starlette, uvicorn |
| **Utils** | msgspec, griffe, getdocs, docling, tree-sitter |

---

## Testing Strategy

1. **Unit Tests**: Each module in isolation (mock external calls)
2. **Integration Tests**: Full update → find → get cycle with test fixtures
3. **MCP Protocol Tests**: Use FastMCP test client
4. **Performance Benchmarks**: Index size, search latency, memory usage
5. **Fixtures**: Small docs sites (e.g., FastAPI, Click, Rich) for reproducible tests

---

## Future Enhancements

- [ ] **Watch mode**: Auto-update on schedule or file changes
- [ ] **Custom sources**: User-defined fetch plugins
- [ ] **Multi-language**: Detect and filter by programming language
- [ ] **Code extraction**: Parse code blocks separately with tree-sitter
- [ ] **Docling integration**: PDF → Markdown for offline manuals
- [ ] **Griffe integration**: Python symbol index for stdlib/packages
- [ ] **Web UI**: Browse indexed docs locally
- [ ] **Remote sync**: Push/pull index to shared storage