"""Fetch module - HTTP, HTML to Markdown, source detection, and crawling."""

from coldcontext.fetch.http import HTTPClient, fetch_text, fetch_url
from coldcontext.fetch.markdown import ExtractedContent, html_to_markdown
from coldcontext.fetch.sources import Document, SourceInfo, SourceType, detect_source, fetch_context7_library, fetch_github_repo, fetch_llms_txt, fetch_sitemap
from coldcontext.fetch.crawl import CrawlResult, Crawler, crawl_docs

__all__ = [
    # http
    "HTTPClient",
    "fetch_url",
    "fetch_text",
    # markdown
    "ExtractedContent",
    "html_to_markdown",
    # sources
    "Document",
    "SourceInfo",
    "SourceType",
    "detect_source",
    "fetch_github_repo",
    "fetch_llms_txt",
    "fetch_sitemap",
    "fetch_context7_library",
    # crawl
    "CrawlResult",
    "Crawler",
    "crawl_docs",
]