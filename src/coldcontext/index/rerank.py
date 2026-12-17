"""Reranking using FlashRank cross-encoder."""

from typing import List, Dict, Any, Optional

from flashrank import Ranker, RerankRequest

from coldcontext.config import get_settings


class Reranker:
    """FlashRank wrapper for cross-encoder reranking."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        max_length: Optional[int] = None,
        cache_dir: Optional[str] = None,
    ):
        settings = get_settings()
        self.model_name = model_name or settings.rerank_model
        self.max_length = max_length or settings.rerank_max_length
        self.cache_dir = cache_dir
        self._ranker: Optional[Ranker] = None

    @property
    def ranker(self) -> Ranker:
        if self._ranker is None:
            kwargs = {"model_name": self.model_name, "max_length": self.max_length}
            if self.cache_dir:
                kwargs["cache_dir"] = self.cache_dir
            self._ranker = Ranker(**kwargs)
        return self._ranker

    def rerank(
        self,
        query: str,
        passages: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """Rerank passages for a query.

        Args:
            query: The search query
            passages: List of dicts with 'id', 'text', and optional 'meta'
            top_k: Number of top results to return

        Returns:
            Reranked passages with 'score' added
        """
        if not passages:
            return []

        # Convert to FlashRank format
        fr_passages = []
        for p in passages:
            fr_passages.append({
                "id": p.get("id", 0),
                "text": p.get("text", ""),
                "meta": p.get("meta", {}),
            })

        request = RerankRequest(query=query, passages=fr_passages)
        results = self.ranker.rerank(request)

        # Sort by score descending and take top_k
        results.sort(key=lambda x: x.get("score", 0), reverse=True)
        return results[:top_k]


def create_reranker(settings=None) -> Reranker:
    """Create a reranker with configured settings."""
    settings = settings or get_settings()
    return Reranker(settings.rerank_model, settings.rerank_max_length)