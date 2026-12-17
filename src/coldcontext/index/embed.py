"""Embedding using FastEmbed with performance optimizations."""

import concurrent.futures
import os
import numpy as np
from typing import List, Optional

from fastembed import TextEmbedding

from coldcontext.config import get_settings
from coldcontext.performance import get_performance_config, get_embed_executor


def _auto_threads() -> int:
    """Pick a good ONNX intra-op thread count (measured optimal ~12 on 16-core)."""
    cpus = os.cpu_count() or 4
    return max(1, min(12, cpus))


class Embedder:
    """FastEmbed wrapper for generating embeddings with performance optimizations."""

    def __init__(self, model_name: Optional[str] = None, batch_size: Optional[int] = None, threads: Optional[int] = None):
        settings = get_settings()
        self.model_name = model_name or settings.embed_model
        self.batch_size = batch_size or settings.embed_batch_size
        self.threads = threads if threads is not None else _auto_threads()
        self._model: Optional[TextEmbedding] = None
        self._config = get_performance_config()

    @property
    def model(self) -> TextEmbedding:
        if self._model is None:
            # Static numpy models (Model2Vec/potion) don't accept ONNX thread settings
            if "potion" in self.model_name.lower() or "minishlab" in self.model_name.lower():
                self._model = TextEmbedding(model_name=self.model_name)
            else:
                self._model = TextEmbedding(model_name=self.model_name, threads=self.threads)
        return self._model

    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts. Returns (n_texts, dim) array."""
        if not texts:
            return np.array([]).reshape(0, self.model._model.get_sentence_embedding_dimension())

        embeddings = list(self.model.embed(texts, batch_size=self.batch_size))
        return np.array(embeddings, dtype=np.float32)

    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text. Returns (dim,) array."""
        return self.embed([text])[0]

    def embed_parallel(self, texts: List[str], batch_size: Optional[int] = None) -> np.ndarray:
        """Embed texts in parallel batches."""
        if not texts:
            return np.array([]).reshape(0, self.dimension)
        
        batch_size = batch_size or self._config.embed_batch_size
        batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
        
        def embed_batch(batch):
            return self.embed(batch)
        
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self._config.max_embed_workers
        ) as executor:
            futures = [executor.submit(embed_batch, batch) for batch in batches]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]
        
        # Concatenate results
        return np.vstack(results) if results else np.array([]).reshape(0, self.dimension)

    async def embed_async(self, texts: List[str], batch_size: Optional[int] = None) -> np.ndarray:
        """Embed texts asynchronously in parallel batches."""
        if not texts:
            return np.array([]).reshape(0, self.dimension)
        
        batch_size = batch_size or self._config.embed_batch_size
        batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
        
        loop = asyncio.get_running_loop()
        
        async def embed_batch(batch):
            return await loop.run_in_executor(
                get_embed_executor(),
                lambda: self.embed(batch)
            )
        
        tasks = [embed_batch(batch) for batch in batches]
        results = await asyncio.gather(*tasks)
        
        return np.vstack(results) if results else np.array([]).reshape(0, self.dimension)

    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text. Returns (dim,) array."""
        return self.embed([text])[0]

    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        return self.model._model.get_sentence_embedding_dimension()


def create_embedder(settings=None) -> Embedder:
    """Create an embedder with configured settings."""
    settings = settings or get_settings()
    return Embedder(settings.embed_model, settings.embed_batch_size)