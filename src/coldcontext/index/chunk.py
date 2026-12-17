"""Chunking using Chonkie - supports both semantic and recursive chunking."""

from dataclasses import dataclass
from typing import List, Optional

from chonkie import RecursiveChunker, SemanticChunker

from coldcontext.config import get_settings


@dataclass
class Chunk:
    """A text chunk with metadata."""
    text: str
    start_index: int
    end_index: int
    token_count: int


def create_chunker(settings=None, use_semantic: bool = False):
    """Create a chunker with configured settings.
    
    Args:
        settings: Settings object
        use_semantic: If True, use SemanticChunker (requires embedding model).
                     If False, use RecursiveChunker (no embeddings, faster).
    """
    settings = settings or get_settings()
    
    if use_semantic:
        return SemanticChunker(
            embedding_model=settings.embed_model,
            threshold=settings.chunk_threshold,
            chunk_size=settings.chunk_size,
            similarity_window=settings.similarity_window,
            skip_window=settings.skip_window,
        )
    else:
        # RecursiveChunker - no embeddings needed, much faster
        return RecursiveChunker(
            chunk_size=settings.chunk_size,
        )


def chunk_document(text: str, chunker=None, use_semantic: bool = False) -> List[Chunk]:
    """Chunk a document into chunks."""
    chunker = chunker or create_chunker(use_semantic=use_semantic)
    chonkie_chunks = chunker.chunk(text)

    return [
        Chunk(
            text=chunk.text,
            start_index=chunk.start_index,
            end_index=chunk.end_index,
            token_count=chunk.token_count,
        )
        for chunk in chonkie_chunks
    ]


def chunk_documents(texts: List[str], chunker=None, use_semantic: bool = False) -> List[List[Chunk]]:
    """Chunk multiple documents."""
    chunker = chunker or create_chunker(use_semantic=use_semantic)
    return [chunk_document(text, chunker) for text in texts]