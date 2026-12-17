"""FastMCP server for ColdContext."""

from typing import List, Optional

from fastmcp import FastMCP
from pydantic import BaseModel, Field

from coldcontext.config import Settings
from coldcontext.service import ColdContextService, LibraryMatch, SearchResult


# Pydantic models for MCP tool schemas
class LibraryMatchModel(BaseModel):
    library_id: str = Field(description="ColdContext library ID")
    name: str = Field(description="Library name")
    source_type: str = Field(description="Source type (github, context7, etc.)")
    description: Optional[str] = Field(default=None, description="Library description")
    version_count: int = Field(description="Number of indexed versions")
    latest_version: Optional[str] = Field(default=None, description="Latest version")
    score: float = Field(description="Match confidence score")


class SearchResultModel(BaseModel):
    library: str = Field(description="Library name")
    version: str = Field(description="Library version")
    title: Optional[str] = Field(default=None, description="Section title")
    source_url: str = Field(description="Original source URL")
    text: str = Field(description="Documentation text")
    score: float = Field(description="Relevance score")
    language: Optional[str] = Field(default=None, description="Programming language")


# Initialize FastMCP server
mcp = FastMCP(
    "ColdContext",
    instructions="""
ColdContext provides offline documentation lookup for AI coding agents.

Available tools:
- resolve_library_id: Find a library by name and get its ColdContext ID
- query_docs: Search documentation for a specific library and question
- search_docs: Search across all indexed libraries

Workflow:
1. Use resolve_library_id when the user mentions a library by name (e.g., "React", "FastAPI")
2. Use query_docs with the library_id to get specific documentation
3. Use search_docs for broad questions when you don't know which library
""",
)

# Global service instance
_service: Optional[ColdContextService] = None


def get_service() -> ColdContextService:
    global _service
    if _service is None:
        _service = ColdContextService(Settings())
    return _service


@mcp.tool
def resolve_library_id(library_name: str, query: str) -> List[LibraryMatchModel]:
    """Resolve a library name to ColdContext library IDs.

    Use this when the user mentions a library by name (e.g., "React", "FastAPI", "Next.js")
    and you need to find the exact library ID for query_docs.

    Args:
        library_name: Library name to search for (e.g., "Next.js", "React", "Pydantic")
        query: What the user wants to do with the library (helps rank matches)
    """
    service = get_service()
    matches = service.resolve_library(library_name, query)

    return [
        LibraryMatchModel(
            library_id=m.library_id,
            name=m.name,
            source_type=m.source_type,
            description=m.description,
            version_count=m.version_count,
            latest_version=m.latest_version,
            score=m.score,
        )
        for m in matches
    ]


@mcp.tool
def query_docs(
    library_id: str,
    query: str,
    language: Optional[str] = None,
    version: Optional[str] = None,
    top_k: int = 10,
) -> List[SearchResultModel]:
    """Fetch documentation for a specific library and question.

    Call resolve_library_id first unless the user provides a library ID.

    Args:
        library_id: Exact ColdContext library ID (e.g., "fastapi", "vercel/next.js")
        query: Specific question about the library (e.g., "How to configure CORS?")
        language: Preferred programming language for code examples
        version: Version to query (e.g., "0.115.0", "latest")
        top_k: Number of results to return
    """
    service = get_service()
    results = service.get(library_id, version, query, top_k)

    return [
        SearchResultModel(
            library=r.library,
            version=r.version,
            title=r.title,
            source_url=r.source_url,
            text=r.text,
            score=r.score,
            language=r.language,
        )
        for r in results
    ]


@mcp.tool
def search_docs(query: str, top_k: int = 10) -> List[SearchResultModel]:
    """Search across all indexed documentation libraries.

    Use for broad questions when you don't know which library.

    Args:
        query: Natural language question
        top_k: Number of results to return
    """
    service = get_service()
    results = service.find(query, top_k=top_k)

    return [
        SearchResultModel(
            library=r.library,
            version=r.version,
            title=r.title,
            source_url=r.source_url,
            text=r.text,
            score=r.score,
            language=r.language,
        )
        for r in results
    ]


def run_mcp(transport: str = "stdio", host: str = "127.0.0.1", port: int = 9000):
    """Run the MCP server."""
    if transport == "http":
        mcp.run(transport="http", host=host, port=port)
    else:
        mcp.run()