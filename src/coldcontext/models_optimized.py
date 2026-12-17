"""
Optimized data models using both msgspec (for serialization/validation) 
and slotted dataclasses (for internal high-performance objects).
"""

import msgspec
from dataclasses import dataclass, field
from typing import Optional, List, Any
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from coldcontext.fetch import SourceType


class SourceType(str, Enum):
    CONTEXT7 = "context7"
    GITHUB = "github"
    LLMS_TXT = "llms_txt"
    SITEMAP = "sitemap"
    HTML_CRAWL = "html_crawl"
    DOCS = "docs"
    UNKNOWN = "unknown"


# ============================================================================
# EXTERNAL BOUNDARIES - msgspec Structs (Serialization/Validation)
# Use for: API boundaries, DB storage, inter-process communication, config files
# ============================================================================

class SourceTypeMS(msgspec.Struct):
    """msgspec version for serialization."""
    value: str


class FetchedDocument(msgspec.Struct):
    """A fetched document with metadata - for serialization."""
    library_name: str
    version: str
    url: str
    title: Optional[str] = None
    markdown: str
    language: Optional[str] = None
    source_type: str
    content_hash: str


class ChunkedDocument(msgspec.Struct):
    """A document chunked into pieces - for serialization."""
    library_name: str
    version: str
    url: str
    source_type: str
    title: Optional[str] = None
    language: Optional[str] = None
    chunks: List[str]
    chunk_indices: List[int]
    content_hashes: List[str]


class EmbeddedChunks(msgspec.Struct):
    """Chunks with embeddings - for serialization."""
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


class PipelineLibraryMS(msgspec.Struct):
    """Library configuration for pipeline - for serialization."""
    name: str
    source: str
    version: str
    url: Optional[str] = None
    repo: Optional[str] = None
    repo_ref: Optional[str] = None
    docs_path: Optional[str] = None
    source_type: Optional[str] = None
    description: Optional[str] = None


class PipelineStatsMS(msgspec.Struct):
    """Statistics for pipeline execution - for serialization."""
    fetch_time: float = 0.0
    parse_time: float = 0.0
    embed_time: float = 0.0
    store_time: float = 0.0
    total_documents: int = 0
    total_chunks: int = 0
    total_libraries: int = 0
    successful_libraries: int = 0
    failed_libraries: int = 0
    errors: List[str] = msgspec.field(default_factory=list)


# ============================================================================
# INTERNAL HIGH-PERFORMANCE OBJECTS - Slotted Dataclasses
# Use for: Internal pipeline processing, in-memory operations, hot paths
# ============================================================================

@dataclass(slots=True)
class FetchedDocumentInternal:
    """Internal version - fast attribute access, no serialization overhead."""
    library_name: str
    version: str
    url: str
    title: Optional[str]
    markdown: str
    language: Optional[str]
    source_type: str
    content_hash: str
    
    def to_ms(self) -> 'FetchedDocument':
        """Convert to msgspec for serialization."""
        return FetchedDocument(
            library_name=self.library_name,
            version=self.version,
            url=self.url,
            title=self.title,
            markdown=self.markdown,
            language=self.language,
            source_type=self.source_type,
            content_hash=self.content_hash,
        )


@dataclass(slots=True)
class ChunkItemInternal:
    """Single chunk item - optimized for hot path processing."""
    library_name: str
    version: str
    version_id: int
    library_id: int
    url: str
    title: str
    language: Optional[str]
    source_type: str
    chunk_idx: int
    text: str
    content_hash: str
    vector: Optional[List[float]] = field(default=None, repr=False)


@dataclass(slots=True)
class EmbeddedChunkInternal:
    """Embedded chunk for internal processing."""
    library_name: str
    version: str
    version_id: int
    library_id: int
    chunk_idx: int
    text: str
    vector: List[float]
    title: str
    source_url: str
    language: Optional[str]
    content_hash: str


@dataclass(slots=True)
class PipelineLibraryInternal:
    """Internal pipeline library config."""
    name: str
    source: str
    version: str
    url: Optional[str] = None
    repo: Optional[str] = None
    repo_ref: Optional[str] = None
    docs_path: Optional[str] = None
    source_type: Optional[str] = None
    description: Optional[str] = None
    
    def to_ms(self) -> 'PipelineLibraryMS':
        return PipelineLibraryMS(
            name=self.name,
            source=self.source,
            version=self.version,
            url=self.url,
            repo=self.repo,
            repo_ref=self.repo_ref,
            docs_path=self.docs_path,
            source_type=self.source_type,
            description=self.description,
        )


@dataclass(slots=True)
class PipelineStatsInternal:
    """Internal stats tracking - fast attribute updates."""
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
    
    def to_ms(self) -> 'PipelineStatsMS':
        return PipelineStatsMS(
            fetch_time=self.fetch_time,
            parse_time=self.parse_time,
            embed_time=self.embed_time,
            store_time=self.store_time,
            total_documents=self.total_documents,
            total_chunks=self.total_chunks,
            total_libraries=self.total_libraries,
            successful_libraries=self.successful_libraries,
            failed_libraries=self.failed_libraries,
            errors=self.errors,
        )


# ============================================================================
# CONVERSION HELPERS
# ============================================================================

def fetched_doc_to_internal(doc: FetchedDocument) -> FetchedDocumentInternal:
    """Convert msgspec to internal slotted dataclass."""
    return FetchedDocumentInternal(
        library_name=doc.library_name,
        version=doc.version,
        url=doc.url,
        title=doc.title,
        markdown=doc.markdown,
        language=doc.language,
        source_type=doc.source_type,
        content_hash=doc.content_hash,
    )


def fetched_doc_to_ms(doc: FetchedDocumentInternal) -> FetchedDocument:
    """Convert internal to msgspec."""
    return doc.to_ms()


def pipeline_lib_to_internal(lib: PipelineLibraryMS) -> PipelineLibraryInternal:
    """Convert msgspec to internal slotted dataclass."""
    return PipelineLibraryInternal(
        name=lib.name,
        source=lib.source,
        version=lib.version,
        url=lib.url,
        repo=lib.repo,
        repo_ref=lib.repo_ref,
        docs_path=lib.docs_path,
        source_type=lib.source_type,
        description=lib.description,
    )


def pipeline_lib_to_ms(lib: PipelineLibraryInternal) -> PipelineLibraryMS:
    """Convert internal to msgspec."""
    return lib.to_ms()


def stats_to_ms(stats: PipelineStatsInternal) -> 'PipelineStatsMS':
    """Convert internal stats to msgspec."""
    return stats.to_ms()


# ============================================================================
# FAST SERIALIZATION HELPERS
# ============================================================================

def encode_json(obj: msgspec.Struct) -> bytes:
    """Encode msgspec struct to JSON bytes."""
    return msgspec.json.encode(obj)


def decode_json(cls: type, data: bytes):
    """Decode JSON bytes to msgspec struct."""
    return msgspec.json.decode(data, type=cls)


def encode_msgpack(obj: msgspec.Struct) -> bytes:
    """Encode msgspec struct to MessagePack bytes (faster than JSON)."""
    return msgspec.msgpack.encode(obj)


def decode_msgpack(cls: type, data: bytes):
    """Decode MessagePack bytes to msgspec struct."""
    return msgspec.msgpack.decode(data, type=cls)