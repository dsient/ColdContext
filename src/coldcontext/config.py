"""Configuration management for ColdContext."""

from pathlib import Path
from typing import Literal, Optional

import platformdirs
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """ColdContext settings with environment variable support."""

    # Storage
    data_dir: Path = Field(
        default_factory=lambda: Path(platformdirs.user_data_dir("coldcontext")),
        description="Root data directory",
    )
    db_path: Path = Field(
        default_factory=lambda: Path(platformdirs.user_data_dir("coldcontext")) / "coldcontext.db",
        description="SQLite database path",
    )
    lancedb_path: Path = Field(
        default_factory=lambda: Path(platformdirs.user_data_dir("coldcontext")) / "lancedb",
        description="LanceDB directory path",
    )

    # Fetching
    http_timeout: float = Field(default=30.0, description="HTTP request timeout in seconds")
    max_retries: int = Field(default=3, description="Maximum HTTP retries")
    crawl_delay: float = Field(default=0.1, description="Delay between crawl requests in seconds")
    respect_robots_txt: bool = Field(default=True, description="Respect robots.txt")
    user_agent: str = Field(
        default="ColdContext/0.1.0 (+https://github.com/DSiENT/ColdContext)",
        description="User agent string",
    )

    # Chunking
    chunk_size: int = Field(default=512, description="Maximum characters per chunk")
    chunk_threshold: float = Field(default=0.7, description="Semantic similarity threshold (0-1)")
    similarity_window: int = Field(default=3, description="Sentences to consider for similarity")
    skip_window: int = Field(default=1, description="Skip-window for merging non-consecutive similar content")
    semantic_chunking: bool = Field(default=False, description="Use semantic chunking (slower, needs embedding model)")

    # Embedding
    # Model2Vec static retrieval embeddings: ~250x faster on CPU than MiniLM
    # (512 dims). FlashRank cross-encoder provides result reranking quality.
    embed_model: str = Field(
        default="minishlab/potion-retrieval-32M",
        description="FastEmbed model name",
    )
    embed_batch_size: int = Field(default=64, description="Embedding batch size")

    # Search
    vector_limit: int = Field(default=50, description="Vector search candidate limit")
    fts_limit: int = Field(default=50, description="FTS search candidate limit")
    rerank_limit: int = Field(default=10, description="Final reranked results limit")
    rerank_model: str = Field(
        default="ms-marco-TinyBERT-L-2-v2",
        description="FlashRank reranker model",
    )
    rerank_max_length: int = Field(default=128, description="Max token length for reranker")

    # MCP
    mcp_transport: Literal["stdio", "http"] = Field(default="stdio", description="MCP transport")
    mcp_host: str = Field(default="127.0.0.1", description="MCP HTTP host")
    mcp_port: int = Field(default=9000, description="MCP HTTP port")

    model_config = SettingsConfigDict(
        env_prefix="COLDCONTEXT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        validate_assignment=True,
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Ensure directories exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.lancedb_path.mkdir(parents=True, exist_ok=True)


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get the global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Reset the global settings (mainly for testing)."""
    global _settings
    _settings = None