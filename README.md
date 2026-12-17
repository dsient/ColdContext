# ColdContext

**ColdContext** is a offline variant of `context7`.

- Uses context7 directly to fill out a local db of usable docs for all things code and programming.
- Also has non-context7 usage, so to be not limited to what context7 has; by adding custom sources.
- Updating local db is easy, can update entire db, or specified targets.
- Made for AI agents.

## Structure

```
ColdContext
├── cli.py          # click/rich-click subcommands
├── mcp_server.py   # fastmcp tools
├── service.py      # update(), find(), get(), list_sources()
├── fetch/          # httpx, trafilatura, markdownify
├── index/          # chonkie, fastembed, LanceDB
├── store/          # SQLite metadata + FTS5
└── config.py       # pydantic-settings + platformdirs
```

---

## Basic Usage
```
ColdContext update <library> --source docs --version 2.x
ColdContext find "how do I configure auth?"
ColdContext get <library> --version 2.x --topic auth
ColdContext mcp
```

## Design details
- Version-aware metadata is essential. Store library, version, source_url, content_hash, fetched_at, chunk_index, title, and language in SQLite. Context7-like behavior is largely about returning docs for the right version.
- Use content hashes for delta updates. update should skip unchanged pages/chunks and mark removed content instead of rebuilding everything.
- Prefer source Markdown over HTML. If the docs have an “Edit this page” link, llms.txt, or a GitHub repo, ingest Markdown first; fall back to HTML crawling.
- Hybrid retrieval is worth it. Use LanceDB vector search + SQLite FTS5 lexical search, merge candidates, then rerank with FlashRank. This mirrors what good docs-MCP systems do.
- Return citations, not raw context dumps. Each get/find result should include source_url, title, version, and the chunk text. That is what makes it usable by coding agents.
- Use SQLite WAL + filelock. If the MCP server is running while update runs, WAL mode and a lock file prevent corruption and half-written indexes.

## Performance & Reliability
- **Streaming pipeline** (`pipeline_v2.py`): overlapped fetch → chunk → embed → store stages with bounded queues and batched transactional writes (one library at a time, ~15–25s per typical docs site, <30s target).
- **Embeddings**: FastEmbed with Model2Vec `minishlab/potion-retrieval-32M` (512-dim static retrieval embeddings — ~250x faster on CPU than MiniLM); reranking via FlashRank cross-encoder.
- **Chunking**: single reused RecursiveChunker per pipeline run, chunk size 512 chars.
- **Fetching**: concurrent crawler (12-page worker pool), link resolution against final redirected URL, retries only on transient errors (connection errors, 429, 5xx), single parse worker (trafilatura fast path + fallback), and shallow sparse `git clone --filter=blob:none --sparse` for GitHub docs.
- **SQLite**: WAL mode, reentrant connection/lock context (safe nested use), busy_timeout, `synchronous=NORMAL`, batched upserts in explicit transactions, automatic integrity check + repair after each library.
- **FTS5**: contentless FTS table with `contentless_delete=1` and delete/reinsert triggers (the earlier `content=chunks` external-content table was invalid and caused `SQLITE_MATFORMED`/corruption on trigger updates; migration rebuilds the index automatically).
- **LanceDB**: one table per library/version, batched appends with single-clear replacement, FTS optimize after full write, incremental streaming writes.
- **Pre-install**: `coldcontext-preinstall.yaml` defines 60+ libraries/groups; `coldcontext preinstall run --group <group>` fills them in.
- **Compression**: zstd smart compression only for large files (≥10MB); pre-installed metadata stays uncompressed.