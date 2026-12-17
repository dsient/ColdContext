"""HTTP client with retries, caching, and polite crawling."""

import asyncio
import hashlib
import os
import time
from pathlib import Path
from typing import Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from coldcontext.config import get_settings


# Global connection pool for connection reuse
_connection_pool: Optional[httpx.AsyncClient] = None
_pool_lock = asyncio.Lock()


def _is_retryable(exc: BaseException) -> bool:
    """Retry only transient failures (connection errors, 429, 5xx); never 4xx like 404."""
    if isinstance(exc, httpx.RequestError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code == 429 or code >= 500
    return False


class HTTPClient:
    """Async HTTP client with retries, rate limiting, and caching."""

    def __init__(self, settings=None, use_pool: bool = True):
        self.settings = settings or get_settings()
        self._client: Optional[httpx.AsyncClient] = None
        self._use_pool = use_pool
        self._last_request_time: dict[str, float] = {}
        self._cache_dir = self.settings.data_dir / "http_cache"
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    async def __aenter__(self):
        if self._use_pool:
            global _connection_pool
            async with _pool_lock:
                if _connection_pool is None:
                    # Create shared connection pool with optimized settings
                    limits = httpx.Limits(
                        max_connections=100,
                        max_keepalive_connections=20,
                        keepalive_expiry=30.0,
                    )
                    _connection_pool = httpx.AsyncClient(
                        timeout=httpx.Timeout(self.settings.http_timeout),
                        headers={"User-Agent": self.settings.user_agent},
                        follow_redirects=True,
                        limits=limits,
                        http2=True,
                    )
                self._client = _connection_pool
        else:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.settings.http_timeout),
                headers={"User-Agent": self.settings.user_agent},
                follow_redirects=True,
                http2=True,
            )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if not self._use_pool and self._client:
            await self._client.aclose()
            self._client = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("HTTPClient not initialized. Use async context manager.")
        return self._client

    def _get_cache_path(self, url: str) -> Path:
        """Get cache file path for a URL."""
        key = hashlib.sha256(url.encode()).hexdigest()[:32]
        return self._cache_dir / f"{key}.cache"

    def _get_cached(self, url: str) -> Optional[httpx.Response]:
        """Get cached response if valid."""
        cache_path = self._get_cache_path(url)
        if not cache_path.exists():
            return None

        try:
            import pickle
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)

            # Check if cache is still valid (24 hours)
            if time.time() - cached["timestamp"] < 86400:
                return cached["response"]
        except Exception:
            pass

        return None

    def _set_cache(self, url: str, response: httpx.Response) -> None:
        """Cache a response."""
        cache_path = self._get_cache_path(url)
        try:
            import pickle
            with open(cache_path, "wb") as f:
                pickle.dump({"timestamp": time.time(), "response": response}, f)
        except Exception:
            pass

    async def _respect_crawl_delay(self, url: str) -> None:
        """Enforce crawl delay per domain."""
        from urllib.parse import urlparse
        domain = urlparse(url).netloc
        now = time.time()
        last = self._last_request_time.get(domain, 0)
        elapsed = now - last
        if elapsed < self.settings.crawl_delay:
            await asyncio.sleep(self.settings.crawl_delay - elapsed)
        self._last_request_time[domain] = time.time()

    @retry(
        wait=wait_exponential_jitter(initial=0.5, max=4),
        stop=stop_after_attempt(3),
        retry=retry_if_exception(_is_retryable),
    )
    async def get(self, url: str, use_cache: bool = True) -> httpx.Response:
        """GET request with retries and caching."""
        # Check cache first
        if use_cache:
            cached = self._get_cached(url)
            if cached:
                return cached

        await self._respect_crawl_delay(url)

        response = await self.client.get(url)
        response.raise_for_status()

        if use_cache:
            self._set_cache(url, response)

        return response

    async def head(self, url: str) -> httpx.Response:
        """HEAD request."""
        await self._respect_crawl_delay(url)
        response = await self.client.head(url)
        response.raise_for_status()
        return response


async def fetch_url(url: str, use_cache: bool = True) -> httpx.Response:
    """Convenience function to fetch a single URL."""
    async with HTTPClient() as client:
        return await client.get(url, use_cache=use_cache)


async def fetch_text(url: str, use_cache: bool = True) -> str:
    """Fetch URL and return text content."""
    response = await fetch_url(url, use_cache=use_cache)
    return response.text


async def close_connection_pool():
    """Close the global connection pool."""
    global _connection_pool
    async with _pool_lock:
        if _connection_pool is not None:
            await _connection_pool.aclose()
            _connection_pool = None