"""HTML to Markdown conversion using trafilatura, markdownify, and selectolax (lexbor)."""

import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urljoin, urlparse

import markdownify
import trafilatura
from selectolax.lexbor import LexborHTMLParser as HTMLParser


@dataclass
class ExtractedContent:
    """Extracted content from a web page."""
    title: Optional[str]
    markdown: str
    url: str
    language: Optional[str] = None


def clean_html(html: str, base_url: str) -> str:
    """Clean HTML by removing navigation, footer, scripts, styles, etc."""
    tree = HTMLParser(html)

    # Remove unwanted elements
    for selector in [
        "nav", "footer", "aside", "header",
        "script", "style", "noscript",
        "[role='navigation']", "[role='banner']", "[role='contentinfo']",
        ".navigation", ".nav", ".sidebar", ".footer", ".header",
        "#navigation", "#nav", "#sidebar", "#footer", "#header",
        ".cookie", ".banner", ".popup", ".modal",
        "[class*='cookie']", "[class*='banner']", "[id*='cookie']",
    ]:
        for node in tree.css(selector):
            node.decompose()

    # Remove empty elements
    for node in tree.css("*"):
        if node.tag in ("div", "span", "section", "article", "main") and not node.text(strip=True):
            # Check if it has no meaningful children
            if not any(child.tag not in ("script", "style") for child in node.iter()):
                node.decompose()

    # Convert relative URLs to absolute
    for link in tree.css("a[href]"):
        href = link.attributes.get("href", "")
        if href and not href.startswith(("http://", "https://", "mailto:", "#", "javascript:")):
            link.attributes["href"] = urljoin(base_url, href)

    for img in tree.css("img[src]"):
        src = img.attributes.get("src", "")
        if src and not src.startswith(("http://", "https://", "data:")):
            img.attributes["src"] = urljoin(base_url, src)

    return tree.html


def extract_with_trafilatura(html: str, url: str, title: Optional[str] = None, fast: bool = False) -> Optional[ExtractedContent]:
    """Extract main content using trafilatura (single parse, no metadata pass)."""
    try:
        result = trafilatura.extract(
            html,
            url=url,
            fast=fast,
            include_tables=True,
            include_links=True,
            include_images=True,
            include_formatting=True,
            output_format="markdown",
        )

        if result:
            return ExtractedContent(
                title=title,
                markdown=result,
                url=url,
            )
    except Exception:
        pass

    return None


def extract_with_markdownify(html: str, url: str) -> ExtractedContent:
    """Fallback extraction using markdownify."""
    tree = HTMLParser(html)

    # Try to find main content area
    main_content = None
    for selector in ["main", "article", "[role='main']", ".content", "#content", ".documentation", "#documentation"]:
        main_content = tree.css_first(selector)
        if main_content:
            break

    if main_content is None:
        main_content = tree.body or tree

    # Get title
    title = None
    h1 = tree.css_first("h1")
    if h1:
        title = h1.text(strip=True)

    # Convert to markdown
    md = markdownify.markdownify(
        main_content.html,
        heading_style="ATX",
        bullets="-",
        strip=["script", "style", "nav", "footer", "aside"],
    )

    # Clean up excessive whitespace
    md = re.sub(r"\n{3,}", "\n\n", md)
    md = re.sub(r"[ \t]+", " ", md)

    return ExtractedContent(
        title=title,
        markdown=md.strip(),
        url=url,
    )


def detect_language_from_url(url: str) -> Optional[str]:
    """Detect programming language from URL path."""
    path = urlparse(url).path.lower()

    lang_patterns = {
        "python": ["/python/", "/py/", "python", "pydantic", "fastapi", "django", "flask"],
        "javascript": ["/js/", "/javascript/", "javascript", "node", "npm", "react", "vue", "nextjs"],
        "typescript": ["/ts/", "/typescript/", "typescript", "tsx"],
        "rust": ["/rust/", "rust", "cargo", "crates.io"],
        "go": ["/go/", "/golang/", "golang"],
        "java": ["/java/", "java", "maven", "gradle"],
        "csharp": ["/csharp/", "/dotnet/", ".net", "c#", "nuget"],
        "cpp": ["/cpp/", "/c++/", "c++", "cmake"],
        "ruby": ["/ruby/", "ruby", "gem", "bundler"],
        "php": ["/php/", "php", "composer", "laravel", "symfony"],
    }

    for lang, patterns in lang_patterns.items():
        for pattern in patterns:
            if pattern in path:
                return lang

    return None


def _extract_title(html: str) -> Optional[str]:
    """Get page title quickly from h1 or <title>."""
    try:
        tree = HTMLParser(html)
        h1 = tree.css_first("h1")
        if h1:
            t = h1.text(strip=True)
            if t:
                return t
        title_node = tree.css_first("title")
        if title_node:
            t = title_node.text(strip=True)
            if t:
                return t
    except Exception:
        pass
    return None


def html_to_markdown(html: str, url: str) -> ExtractedContent:
    """Convert HTML to clean markdown with best available method."""
    title = _extract_title(html)

    # Fast trafilatura pass first (about 20% faster); fall back to full pass
    result = extract_with_trafilatura(html, url, title=title, fast=True)
    if result and len(result.markdown) > 100:
        result.language = detect_language_from_url(url)
        return result

    result = extract_with_trafilatura(html, url, title=title, fast=False)
    if result and len(result.markdown) > 100:
        result.language = detect_language_from_url(url)
        return result

    # Fallback to markdownify on cleaned HTML
    cleaned_html = clean_html(html, url)
    result = extract_with_markdownify(cleaned_html, url)
    if title:
        result.title = title
    result.language = detect_language_from_url(url)
    return result