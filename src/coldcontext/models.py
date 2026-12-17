"""
High-performance data models using msgspec for fast serialization/validation.
"""

import msgspec
from typing import Optional, List
from enum import Enum
from dataclasses import dataclass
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


# msgspec Structs for high-performance serialization/validation
class FetchedDocument(msgspec.Struct):
    """A fetched document with metadata."""
    library_name: str
    version: str
    url: str
    title: Optional[str] = None
    markdown: str
    language: Optional[str] = None
    source_type: str
    content_hash: str


class ChunkedDocument(msgspec.Struct):
    """A document chunked into pieces."""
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


class PipelineLibrary(msgspec.Struct):
    """Library configuration for pipeline."""
    name: str
    source: str
    version: str
    url: Optional[str] = None
    repo: Optional[str] = None
    repo_ref: Optional[str] = None
    docs_path: Optional[str] = None
    source_type: Optional[str] = None
    description: Optional[str] = None


class PipelineStats(msgspec.Struct):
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
    errors: List[str] = msgspec.field(default_factory=list)


# Fast serialization helpers
def encode_json(obj: msgspec.Struct) -> bytes:
    """Encode msgspec struct to JSON bytes."""
    return msgspec.json.encode(obj)


def decode_json(cls: type, data: bytes) -> msgspec.Struct:
    """Decode JSON bytes to msgspec struct."""
    return msgspec.json.decode(data, type=cls)