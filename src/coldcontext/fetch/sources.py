"""Source detection and fetching for different documentation sources."""

import re
import subprocess
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional
from urllib.parse import urljoin, urlparse

import httpx
from selectolax.lexbor import LexborHTMLParser as HTMLParser

from coldcontext.fetch.http import HTTPClient
from coldcontext.fetch.markdown import ExtractedContent, html_to_markdown
from coldcontext.config import get_settings


class SourceType(str, Enum):
    CONTEXT7 = "context7"
    GITHUB = "github"
    DOCS = "docs"
    LLMS_TXT = "llms_txt"
    SITEMAP = "sitemap"
    HTML_CRAWL = "html_crawl"
    UNKNOWN = "unknown"


@dataclass
class Document:
    """A fetched document."""
    url: str
    title: Optional[str]
    markdown: str
    language: Optional[str] = None
    source_type: SourceType = SourceType.UNKNOWN


@dataclass
class SourceInfo:
    """Information about a detected source."""
    source_type: SourceType
    base_url: str
    repo_owner: Optional[str] = None
    repo_name: Optional[str] = None
    repo_ref: Optional[str] = None
    llms_txt_url: Optional[str] = None
    sitemap_url: Optional[str] = None
    confidence: float = 0.0


async def detect_source(url: str, client: Optional[HTTPClient] = None) -> SourceInfo:
    """Detect the best source strategy for a documentation URL."""
    parsed = urlparse(url)
    base_url = f"{parsed.scheme}://{parsed.netloc}"

    # Check for GitHub repo
    github_match = re.match(r"github\.com[:/]([^/]+)/([^/]+)", url)
    if github_match:
        owner, repo = github_match.groups()
        repo = repo.replace(".git", "")
        return SourceInfo(
            source_type=SourceType.GITHUB,
            base_url=base_url,
            repo_owner=owner,
            repo_name=repo,
            confidence=0.9,
        )

    # Check for "Edit this page" link pointing to GitHub
    if client is None:
        client = HTTPClient()
        async with client:
            return await _detect_source_with_client(url, base_url, client)
    else:
        return await _detect_source_with_client(url, base_url, client)


async def _detect_source_with_client(url: str, base_url: str, client: HTTPClient) -> SourceInfo:
    """Detect source with an existing HTTP client."""
    try:
        response = await client.get(url)
        html = response.text
        tree = HTMLParser(html)

        # Check for "Edit this page" link
        edit_links = tree.css("a[href*='github.com'][href*='edit'], a[href*='github.com'][href*='blob']")
        for link in edit_links:
            href = link.attributes.get("href", "")
            github_match = re.search(r"github\.com[:/]([^/]+)/([^/]+)", href)
            if github_match:
                owner, repo = github_match.groups()
                repo = repo.replace(".git", "")
                # Extract ref/branch from URL
                ref_match = re.search(r"/(blob|edit)/([^/]+)/", href)
                ref = ref_match.group(2) if ref_match else "main"
                return SourceInfo(
                    source_type=SourceType.GITHUB,
                    base_url=base_url,
                    repo_owner=owner,
                    repo_name=repo,
                    repo_ref=ref,
                    confidence=0.85,
                )

        # Check for llms.txt
        llms_urls = [urljoin(base_url, "/llms.txt"), urljoin(base_url, "/llms-full.txt")]
        for llms_url in llms_urls:
            try:
                resp = await client.get(llms_url)
                if resp.status_code == 200 and len(resp.text) > 10:
                    return SourceInfo(
                        source_type=SourceType.LLMS_TXT,
                        base_url=base_url,
                        llms_txt_url=llms_url,
                        confidence=0.8,
                    )
            except Exception:
                pass

        # Check for sitemap
        sitemap_urls = [
            urljoin(base_url, "/sitemap.xml"),
            urljoin(base_url, "/sitemap_index.xml"),
            urljoin(base_url, "/sitemap.txt"),
        ]
        for sitemap_url in sitemap_urls:
            try:
                resp = await client.get(sitemap_url)
                if resp.status_code == 200 and ("<urlset" in resp.text or "<sitemapindex" in resp.text or "\n" in resp.text):
                    return SourceInfo(
                        source_type=SourceType.SITEMAP,
                        base_url=base_url,
                        sitemap_url=sitemap_url,
                        confidence=0.7,
                    )
            except Exception:
                pass

        # Check if it's a known Context7 library pattern
        # Context7 uses format like /vercel/next.js or similar
        if "/context7" in base_url or "context7.com" in base_url:
            return SourceInfo(
                source_type=SourceType.CONTEXT7,
                base_url=base_url,
                confidence=0.9,
            )

    except Exception:
        pass

    # Default to HTML crawl
    return SourceInfo(
        source_type=SourceType.HTML_CRAWL,
        base_url=base_url,
        confidence=0.5,
    )


def _clone_github_repo(owner: str, repo: str, ref: str, dest: Path, paths: Optional[List[str]] = None) -> bool:
    """Shallow, sparse clone of a GitHub repo (downloads only docs blobs)."""
    url = f"https://github.com/{owner}/{repo}.git"

    def run(cmd, timeout=180):
        return subprocess.run(cmd, check=True, capture_output=True, timeout=timeout)

    # Try sparse clone on requested ref, then default branch
    sparse_paths = paths or ["docs", "doc", "documentation", "website/docs", "README.md"]
    for branch_args in (["--branch", ref], []):
        try:
            run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                 *branch_args, url, str(dest)])
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue
        try:
            run(["git", "-C", str(dest), "sparse-checkout", "set", *sparse_paths], timeout=120)
            return True
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            # Sparse path may not exist for this repo; keep what was checked out
            return True
    return False


async def fetch_github_repo(
    owner: str,
    repo: str,
    ref: str = "main",
    paths: Optional[List[str]] = None,
) -> List[Document]:
    """Clone a GitHub repo (shallow sparse) and extract markdown files."""
    documents = []

    with tempfile.TemporaryDirectory() as tmpdir:
        repo_path = Path(tmpdir) / repo

        if not _clone_github_repo(owner, repo, ref, repo_path, paths):
            return documents

        # Find markdown files
        md_files = list(repo_path.rglob("*.md")) + list(repo_path.rglob("*.mdx"))
        if paths:
            md_files = [f for f in md_files if any(p in str(f.relative_to(repo_path)) for p in paths)]

        for md_file in md_files[:500]:  # Limit to 500 files
            try:
                content = md_file.read_text(encoding="utf-8")
                rel_path = md_file.relative_to(repo_path)
                # Construct GitHub URL
                github_url = f"https://github.com/{owner}/{repo}/blob/{ref}/{rel_path}"

                # Extract title from first heading
                title = None
                for line in content.split("\n"):
                    if line.startswith("# "):
                        title = line[2:].strip()
                        break

                documents.append(Document(
                    url=github_url,
                    title=title or str(rel_path),
                    markdown=content,
                    language=None,
                    source_type=SourceType.GITHUB,
                ))
            except Exception:
                continue

    return documents


async def fetch_llms_txt(llms_txt_url: str, client: HTTPClient) -> List[Document]:
    """Parse llms.txt and fetch referenced URLs."""
    documents = []

    try:
        response = await client.get(llms_txt_url)
        lines = response.text.strip().split("\n")

        urls = []
        for line in lines:
            line = line.strip()
            if line.startswith("http"):
                urls.append(line)
            elif line and not line.startswith("#"):
                # Relative URL
                urls.append(urljoin(llms_txt_url, line))

        # Fetch each URL
        for url in urls[:200]:  # Limit
            try:
                resp = await client.get(url)
                extracted = html_to_markdown(resp.text, url)
                documents.append(Document(
                    url=url,
                    title=extracted.title,
                    markdown=extracted.markdown,
                    language=extracted.language,
                    source_type=SourceType.LLMS_TXT,
                ))
            except Exception:
                continue

    except Exception:
        pass

    return documents


async def fetch_sitemap(sitemap_url: str, client: HTTPClient, max_urls: int = 500) -> List[str]:
    """Parse sitemap and return list of URLs."""
    urls = []

    try:
        response = await client.get(sitemap_url)
        content = response.text

        tree = HTMLParser(content)

        # Handle sitemap index
        for sitemap in tree.css("sitemap > loc"):
            sub_url = sitemap.text(strip=True)
            if sub_url:
                sub_urls = await fetch_sitemap(sub_url, client, max_urls - len(urls))
                urls.extend(sub_urls)
                if len(urls) >= max_urls:
                    return urls[:max_urls]

        # Handle URL set
        for url_elem in tree.css("url > loc"):
            url = url_elem.text(strip=True)
            if url:
                urls.append(url)
                if len(urls) >= max_urls:
                    break

    except Exception:
        pass

    return urls[:max_urls]


async def fetch_context7_library(lib_id: str, version: str = "latest") -> List[Document]:
    """Fetch documentation from Context7 API (requires API key)."""
    # This would require a Context7 API key
    # For now, return empty - can be implemented when API access is available
    return []