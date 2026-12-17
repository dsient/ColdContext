"""Recursive HTML crawling with politeness and robots.txt respect."""

import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import AsyncIterator, List, Optional, Set
from urllib.parse import urljoin, urlparse
from xml.etree import ElementTree as ET

from coldcontext.fetch.http import HTTPClient
from coldcontext.fetch.markdown import ExtractedContent, html_to_markdown
from coldcontext.fetch.sources import Document, SourceType
from coldcontext.config import get_settings


@dataclass
class CrawlResult:
    """Result of a crawl operation."""
    url: str
    status_code: int
    content_hash: Optional[str]
    document: Optional[Document]
    error: Optional[str] = None


class RobotsTxt:
    """Simple robots.txt parser."""

    def __init__(self, content: str, user_agent: str = "*"):
        self.user_agent = user_agent
        self.disallow: List[str] = []
        self.allow: List[str] = []
        self.crawl_delay: Optional[float] = None
        self._parse(content)

    def _parse(self, content: str):
        current_ua = None
        for line in content.split("\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            if ":" not in line:
                continue

            key, value = line.split(":", 1)
            key = key.strip().lower()
            value = value.strip()

            if key == "user-agent":
                current_ua = value
            elif current_ua and (current_ua == "*" or current_ua == self.user_agent):
                if key == "disallow" and value:
                    self.disallow.append(value)
                elif key == "allow" and value:
                    self.allow.append(value)
                elif key == "crawl-delay":
                    try:
                        self.crawl_delay = float(value)
                    except ValueError:
                        pass

    def can_fetch(self, url: str) -> bool:
        """Check if URL is allowed by robots.txt."""
        parsed = urlparse(url)
        path = parsed.path or "/"

        # Check allow first (more specific)
        for pattern in self.allow:
            if self._match_path(pattern, path):
                return True

        # Check disallow
        for pattern in self.disallow:
            if self._match_path(pattern, path):
                return False

        return True

    def _match_path(self, pattern: str, path: str) -> bool:
        """Match robots.txt pattern against path."""
        # Convert robots.txt pattern to regex
        regex = pattern.replace(".", r"\.").replace("*", ".*")
        return re.match(f"^{regex}", path) is not None


class Crawler:
    """Polite recursive crawler for documentation sites."""

    def __init__(
        self,
        start_url: str,
        max_pages: int = 1000,
        same_domain: bool = True,
        respect_robots_txt: bool = True,
        client: Optional[HTTPClient] = None,
        max_concurrent: int = 12,
    ):
        self.start_url = start_url
        self.max_pages = max_pages
        self.same_domain = same_domain
        self.respect_robots_txt = respect_robots_txt
        self.client = client
        self._own_client = client is None
        self.max_concurrent = max_concurrent

        parsed = urlparse(start_url)
        self.base_domain = parsed.netloc
        self.base_url = f"{parsed.scheme}://{parsed.netloc}"
        self.base_path = parsed.path.rstrip("/")

        self.visited: Set[str] = set()
        self.to_visit: asyncio.Queue[str] = asyncio.Queue()
        self.robots: Optional[RobotsTxt] = None
        self.settings = get_settings()
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._parse_executor: Optional[ThreadPoolExecutor] = None

    async def __aenter__(self):
        if self._own_client:
            self.client = HTTPClient()
            await self.client.__aenter__()

        if self.respect_robots_txt:
            await self._fetch_robots_txt()

        # Single parse worker: avoids GIL contention across concurrent parses
        self._parse_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parse-")
        await self.to_visit.put(self.start_url)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._parse_executor is not None:
            self._parse_executor.shutdown(wait=True, cancel_futures=True)
            self._parse_executor = None
        if self._own_client and self.client:
            await self.client.__aexit__(exc_type, exc_val, exc_tb)

    async def _fetch_robots_txt(self):
        """Fetch and parse robots.txt."""
        robots_url = urljoin(self.base_url, "/robots.txt")
        try:
            resp = await self.client.get(robots_url, use_cache=True)
            self.robots = RobotsTxt(resp.text, self.settings.user_agent)
        except Exception:
            self.robots = None

    def _normalize_url(self, url: str) -> str:
        """Normalize URL by removing fragments and trailing slashes."""
        parsed = urlparse(url)
        # Remove fragment
        normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        if parsed.query:
            normalized += f"?{parsed.query}"
        return normalized.rstrip("/")

    def _should_visit(self, url: str) -> bool:
        """Check if URL should be visited."""
        normalized = self._normalize_url(url)

        if normalized in self.visited:
            return False

        if len(self.visited) >= self.max_pages:
            return False

        parsed = urlparse(normalized)

        # Same domain check
        if self.same_domain and parsed.netloc != self.base_domain:
            return False

        # Path prefix check (stay under base path)
        if self.base_path and not parsed.path.startswith(self.base_path):
            return False

        # Robots.txt check
        if self.robots and not self.robots.can_fetch(normalized):
            return False

        # Skip common non-content paths
        skip_patterns = [
            r"/api/", r"/cdn/", r"/assets/", r"/static/", r"/images/",
            r"/fonts/", r"/css/", r"/js/", r"/javascript/",
            r"\.(pdf|zip|tar|gz|exe|dmg|iso|img|png|jpg|jpeg|gif|svg|ico|woff|woff2|ttf|eot)$",
            r"/search", r"/login", r"/signup", r"/register", r"/account",
            r"/cart", r"/checkout", r"/pricing", r"/billing",
        ]
        for pattern in skip_patterns:
            if re.search(pattern, normalized, re.IGNORECASE):
                return False

        return True

    async def _extract_links(self, html: str, base_url: str) -> List[str]:
        """Extract all links from HTML."""
        from selectolax.lexbor import LexborHTMLParser as HTMLParser

        tree = HTMLParser(html)
        links = []

        # Ensure base_url has trailing slash for proper urljoin with relative paths
        if not base_url.endswith("/"):
            base_url = base_url + "/"

        for link in tree.css("a[href]"):
            href = link.attributes.get("href", "")
            if not href:
                continue

            # Skip anchors, javascript, mailto
            if href.startswith(("#", "javascript:", "mailto:", "tel:")):
                continue

            absolute = urljoin(base_url, href)
            links.append(absolute)

        return links

    def _parse_page_sync(self, html: str, url: str):
        """Parse page HTML into markdown and extract links (CPU-bound, runs in thread)."""
        from selectolax.lexbor import LexborHTMLParser as HTMLParser

        extracted = html_to_markdown(html, url)
        links = []
        tree = HTMLParser(html)
        for link in tree.css("a[href]"):
            href = link.attributes.get("href", "")
            if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
                continue
            links.append(urljoin(url, href))
        return extracted, links

    async def crawl(self) -> AsyncIterator[CrawlResult]:
        """Crawl the site with a concurrent worker pool, yielding results as pages finish."""
        import hashlib

        self.visited = set()
        self.pending = set()

        def stage_url(url: str) -> Optional[str]:
            normalized = self._normalize_url(url)
            if normalized in self.visited or normalized in self.pending:
                return None
            if not self._should_visit(normalized):
                return None
            self.pending.add(normalized)
            return normalized

        async def fetch_and_process(normalized: str) -> CrawlResult:
            self.visited.add(normalized)
            try:
                resp = await self.client.get(normalized, use_cache=True)
                status_code = resp.status_code
                html = resp.text
                content_hash = hashlib.sha256(html.encode()).hexdigest()[:32]

                # CPU-bound parse offloaded to thread so HTTP concurrency continues
                loop = asyncio.get_running_loop()
                final_url = str(resp.url)  # resolved after redirects; correct base for relative links
                extracted, links = await loop.run_in_executor(
                    self._parse_executor, self._parse_page_sync, html, final_url
                )

                document = Document(
                    url=normalized,
                    title=extracted.title,
                    markdown=extracted.markdown,
                    language=extracted.language,
                    source_type=SourceType.HTML_CRAWL,
                )

                for link in links:
                    stage_url(link)

                return CrawlResult(
                    url=normalized,
                    status_code=status_code,
                    content_hash=content_hash,
                    document=document,
                )
            except Exception as e:
                return CrawlResult(
                    url=normalized,
                    status_code=0,
                    content_hash=None,
                    document=None,
                    error=str(e),
                )

        first = stage_url(self.start_url)
        if not first:
            return
        self.pending.discard(first)

        in_flight: Set[asyncio.Task] = set()
        in_flight.add(asyncio.create_task(fetch_and_process(first)))

        try:
            while (in_flight or self.pending) and len(self.visited) < self.max_pages:
                # Fill up to max_concurrent tasks from pending discovery queue
                while self.pending and len(in_flight) < self.max_concurrent and len(self.visited) < self.max_pages:
                    url = self.pending.pop()
                    task = asyncio.create_task(fetch_and_process(url))
                    in_flight.add(task)

                if not in_flight:
                    break

                done, in_flight = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED)

                for task in done:
                    try:
                        result = task.result()
                    except Exception as e:
                        result = CrawlResult(
                            url="unknown", status_code=0, content_hash=None,
                            document=None, error=str(e),
                        )
                    if result is not None:
                        yield result
        finally:
            for task in in_flight:
                task.cancel()


async def crawl_docs(
    start_url: str,
    max_pages: int = 1000,
    same_domain: bool = True,
    respect_robots_txt: bool = True,
    max_concurrent: int = 12,
) -> AsyncIterator[CrawlResult]:
    """Convenience function to crawl a documentation site."""
    async with Crawler(
        start_url=start_url,
        max_pages=max_pages,
        same_domain=same_domain,
        respect_robots_txt=respect_robots_txt,
        max_concurrent=max_concurrent,
    ) as crawler:
        async for result in crawler.crawl():
            yield result