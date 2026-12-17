-- ColdContext SQLite Schema
-- Version: 2 (contentless FTS5 with contentless_delete for safe updates/deletes)

-- Libraries tracked
CREATE TABLE IF NOT EXISTS libraries (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_url TEXT NOT NULL,
    repo_owner TEXT,
    repo_name TEXT,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(name, source_type, source_url)
);

-- Versions per library
CREATE TABLE IF NOT EXISTS versions (
    id INTEGER PRIMARY KEY,
    library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    version TEXT NOT NULL,
    source_url TEXT,
    content_hash TEXT,
    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_latest BOOLEAN DEFAULT FALSE,
    UNIQUE(library_id, version)
);

-- Document chunks (metadata only; vectors in LanceDB)
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    version_id INTEGER NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    title TEXT,
    content_hash TEXT NOT NULL,
    source_url TEXT NOT NULL,
    language TEXT,
    token_count INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(version_id, chunk_index)
);

-- Chunk text content (stored separately for FTS)
CREATE TABLE IF NOT EXISTS chunk_texts (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    text TEXT NOT NULL
);

-- FTS5 virtual table for lexical search.
-- Contentless with contentless_delete=1: supports DELETE ... WHERE rowid = ?.
-- (An external-content table here was invalid: chunks has no `content` column,
--  which caused SQLITE_CORRUPT on every trigger update/delete.)
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title,
    content,
    content='',
    contentless_delete=1,
    tokenize='porter unicode61'
);

-- Triggers to keep FTS in sync
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, title, content) VALUES (new.id, new.title, '');
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    DELETE FROM chunks_fts WHERE rowid = old.id;
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    DELETE FROM chunks_fts WHERE rowid = old.id;
    INSERT INTO chunks_fts(rowid, title, content)
    SELECT new.id, new.title, (SELECT text FROM chunk_texts WHERE chunk_id = new.id);
END;

CREATE TRIGGER IF NOT EXISTS chunk_texts_ai AFTER INSERT ON chunk_texts BEGIN
    DELETE FROM chunks_fts WHERE rowid = new.chunk_id;
    INSERT INTO chunks_fts(rowid, title, content)
    SELECT new.chunk_id, (SELECT title FROM chunks WHERE id = new.chunk_id), new.text;
END;

CREATE TRIGGER IF NOT EXISTS chunk_texts_au AFTER UPDATE ON chunk_texts BEGIN
    DELETE FROM chunks_fts WHERE rowid = old.chunk_id;
    INSERT INTO chunks_fts(rowid, title, content)
    SELECT new.chunk_id, (SELECT title FROM chunks WHERE id = new.chunk_id), new.text;
END;

CREATE TRIGGER IF NOT EXISTS chunk_texts_ad AFTER DELETE ON chunk_texts BEGIN
    DELETE FROM chunks_fts WHERE rowid = old.chunk_id;
END;

-- Crawl/sync state for incremental updates
CREATE TABLE IF NOT EXISTS crawl_state (
    id INTEGER PRIMARY KEY,
    library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    version_id INTEGER NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
    url TEXT NOT NULL,
    status_code INTEGER,
    content_hash TEXT,
    last_crawled TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(version_id, url)
);

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_chunks_version ON chunks(version_id);
CREATE INDEX IF NOT EXISTS idx_chunks_source_url ON chunks(source_url);
CREATE INDEX IF NOT EXISTS idx_versions_library ON versions(library_id);
CREATE INDEX IF NOT EXISTS idx_crawl_state_version ON crawl_state(version_id);