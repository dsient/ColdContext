"""CLI commands for ColdContext."""

import asyncio
import sys
import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from coldcontext.config import Settings
from coldcontext.service import ColdContextService, LibraryInfo, VersionInfo, SearchResult
from coldcontext.preinstall import PreinstallManager, run_preinstall, PreinstallResult


# Prevent Windows legacy console encoding crashes on non-ASCII docs content
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

console = Console()


def get_service(ctx: click.Context) -> ColdContextService:
    """Get or create service from context."""
    if "service" not in ctx.obj:
        ctx.obj["service"] = ColdContextService(Settings())
    return ctx.obj["service"]


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.pass_context
def cli(ctx, verbose):
    """ColdContext - Offline documentation for AI coding agents."""
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose


@cli.command()
@click.argument("library")
@click.option("--source", "-s", type=click.Choice(["auto", "context7", "github", "docs"]), default="auto", help="Source type")
@click.option("--version", "-v", default="latest", help="Version to index")
@click.option("--url", "-u", help="Custom documentation URL (for 'docs' source)")
@click.option("--force", "-f", is_flag=True, help="Force re-index even if unchanged")
@click.option("--semantic/--no-semantic", default=False, help="Use semantic chunking (slower, better quality)")
@click.pass_context
def update(ctx, library, source, version, url, force, semantic):
    """Update/add a library's documentation."""
    service = get_service(ctx)
    
    # Override semantic chunking setting
    service.settings.semantic_chunking = semantic

    async def run_update():
        with console.status(f"[bold blue]Updating {library}@{version}...[/bold blue]"):
            result = await service.update(library, source, version, force, url=url)

        console.print(Panel(
            f"[green]Library:[/green] {library}\n"
            f"[green]Version:[/green] {version}\n"
            f"[green]Source:[/green] {result.source_type.value}\n"
            f"[green]Chunks added:[/green] {result.chunks_added}\n"
            f"[green]Chunks updated:[/green] {result.chunks_updated}\n"
            f"[green]Chunks removed:[/green] {result.chunks_removed}",
            title="Update Complete",
            border_style="green",
        ))

    asyncio.run(run_update())


@cli.command()
@click.argument("query")
@click.option("--library", "-l", help="Limit to specific library")
@click.option("--version", "-v", help="Limit to specific version")
@click.option("--top-k", "-k", default=10, help="Number of results")
@click.option("--format", "fmt", type=click.Choice(["rich", "json", "text"]), default="rich", help="Output format")
@click.pass_context
def find(ctx, query, library, version, top_k, fmt):
    """Search across all indexed documentation."""
    service = get_service(ctx)

    with console.status(f"[bold blue]Searching for: {query}[/bold blue]"):
        results = service.find(query, library, version, top_k)

    if fmt == "json":
        import json
        console.print(json.dumps([{
            "library": r.library,
            "version": r.version,
            "title": r.title,
            "source_url": r.source_url,
            "text": r.text[:500],
            "score": r.score,
        } for r in results], indent=2))
    elif fmt == "text":
        for r in results:
            console.print(f"{r.library}@{r.version} — {r.title or 'Untitled'}")
            console.print(f"  {r.source_url}")
            console.print(f"  {r.text[:300]}...")
            console.print()
    else:
        if not results:
            console.print("[yellow]No results found.[/yellow]")
            return

        table = Table(title=f"Search Results for: {query}")
        table.add_column("Library", style="cyan")
        table.add_column("Version", style="magenta")
        table.add_column("Title", style="yellow")
        table.add_column("Score", style="green", justify="right")
        table.add_column("Preview", style="white")

        for r in results:
            table.add_row(
                r.library,
                r.version,
                r.title or "Untitled",
                f"{r.score:.3f}",
                r.text[:100] + "..." if len(r.text) > 100 else r.text,
            )

        console.print(table)


@cli.command()
@click.argument("library")
@click.option("--version", "-v", help="Specific version (default: latest)")
@click.option("--topic", "-t", help="Topic to search within the library")
@click.option("--top-k", "-k", default=5, help="Number of results")
@click.pass_context
def get(ctx, library, version, topic, top_k):
    """Get documentation for a specific library."""
    service = get_service(ctx)

    with console.status(f"[bold blue]Getting docs for {library}...[/bold blue]"):
        results = service.get(library, version, topic, top_k)

    if not results:
        console.print(f"[yellow]No documentation found for {library}[/yellow]")
        return

    for r in results:
        console.print(Panel(
            r.text,
            title=f"[bold]{r.title or 'Untitled'}[/bold] ([cyan]{r.library}@{r.version}[/cyan])",
            subtitle=f"Source: {r.source_url}",
            border_style="blue",
        ))


@cli.command()
@click.pass_context
def list(ctx):
    """List all indexed libraries and versions."""
    service = get_service(ctx)
    libraries = service.list_sources()

    if not libraries:
        console.print("[yellow]No libraries indexed yet. Run 'coldcontext update <library>' first.[/yellow]")
        return

    table = Table(title="Indexed Libraries")
    table.add_column("Library", style="cyan")
    table.add_column("Source", style="magenta")
    table.add_column("Versions", style="yellow")
    table.add_column("Updated", style="green")

    for lib in libraries:
        table.add_row(
            lib.name,
            lib.source_type,
            ", ".join(lib.versions) if lib.versions else "—",
            lib.updated_at[:19] if lib.updated_at else "—",
        )

    console.print(table)


@cli.command()
@click.argument("library")
@click.pass_context
def versions(ctx, library):
    """List all versions for a library."""
    service = get_service(ctx)
    versions = service.list_versions(library)

    if not versions:
        console.print(f"[yellow]No versions found for {library}[/yellow]")
        return

    table = Table(title=f"Versions for {library}")
    table.add_column("Version", style="cyan")
    table.add_column("Source URL", style="yellow")
    table.add_column("Fetched", style="green")
    table.add_column("Latest", style="magenta", justify="center")

    for v in versions:
        table.add_row(
            v.version,
            v.source_url or "-",
            v.fetched_at[:19] if v.fetched_at else "-",
            "Yes" if v.is_latest else "No",
        )

    console.print(table)


@cli.command()
@click.argument("library")
@click.option("--version", "-v", help="Specific version to remove (default: all)")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation")
@click.pass_context
def remove(ctx, library, version, yes):
    """Remove a library or specific version."""
    service = get_service(ctx)

    if not yes:
        if version:
            confirm = click.confirm(f"Remove {library}@{version}?")
        else:
            confirm = click.confirm(f"Remove ALL versions of {library}?")
        if not confirm:
            console.print("[yellow]Cancelled.[/yellow]")
            return

    success = service.remove(library, version)
    if success:
        console.print(f"[green]Removed {library}{'@' + version if version else ''}[/green]")
    else:
        console.print(f"[red]Failed to remove {library}{'@' + version if version else ''}[/red]")


@cli.command()
@click.option("--transport", type=click.Choice(["stdio", "http"]), default="stdio", help="MCP transport")
@click.option("--host", default="127.0.0.1", help="HTTP host")
@click.option("--port", default=9000, help="HTTP port")
@click.pass_context
def mcp(ctx, transport, host, port):
    """Run MCP server."""
    from coldcontext.mcp_server import run_mcp

    console.print(f"[bold]Starting ColdContext MCP server[/bold] (transport={transport})")
    if transport == "http":
        console.print(f"[cyan]HTTP server on http://{host}:{port}[/cyan]")

    run_mcp(transport, host, port)


@cli.command()
@click.pass_context
def init(ctx):
    """Initialize ColdContext (create config and database)."""
    settings = Settings()
    console.print(f"[green]Data directory:[/green] {settings.data_dir}")
    console.print(f"[green]Database:[/green] {settings.db_path}")
    console.print(f"[green]LanceDB:[/green] {settings.lancedb_path}")
    console.print("[green]ColdContext initialized![/green]")


# ============================================================
# Pre-install commands
# ============================================================

@cli.group()
def preinstall():
    """Pre-install libraries from configuration."""
    pass


@preinstall.command("list-groups")
@click.pass_context
def preinstall_list_groups(ctx):
    """List available pre-install groups."""
    manager = PreinstallManager(Settings())
    config = manager.load_config()
    groups = config.get("groups", {})

    table = Table(title="Pre-install Groups")
    table.add_column("Group", style="cyan")
    table.add_column("Libraries", style="yellow")
    table.add_column("Description", style="white")

    descriptions = {
        "web-core": "Core web development (React, Next.js, Playwright, MDN, Three.js)",
        "python-full": "Python full stack (FastAPI, Pydantic, SQLAlchemy, Rich, etc.)",
        "systems": "Systems programming (C, C++, Rust, Go, Zig, Lua)",
        "databases": "Databases (PostgreSQL, SQLite, Redis)",
        "cloud-devops": "Cloud & DevOps (Cloudflare, AWS, Docker, Kubernetes, Linux)",
        "ai-agents": "AI Coding Agents (OpenCode, Pi, Claude Code, Cursor, VS Code)",
        "os-shells": "Operating Systems & Shells (Linux, Windows, PowerShell, Bash, Zsh)",
        "graphics-games": "Graphics & Game Dev (Blender, Three.js, Godot, Unity)",
        "all": "All libraries (warning: very large)",
    }

    for group_name, libs in groups.items():
        desc = descriptions.get(group_name, "")
        table.add_row(group_name, str(len(libs)), desc)

    console.print(table)


@preinstall.command("list")
@click.option("--group", "-g", help="Filter by group")
@click.pass_context
def preinstall_list(ctx, group):
    """List libraries in pre-install config."""
    manager = PreinstallManager(Settings())
    libraries = manager.get_libraries(group)

    table = Table(title=f"Pre-install Libraries{f' (group: {group})' if group else ''}")
    table.add_column("Name", style="cyan")
    table.add_column("Source", style="magenta")
    table.add_column("Version", style="yellow")
    table.add_column("Repo/URL", style="white")
    table.add_column("Description", style="white")

    for lib in libraries:
        repo_url = ""
        if lib.get("source") == "github":
            repo_url = f"github.com/{lib.get('repo', '')}"
        elif lib.get("source") == "docs":
            repo_url = lib.get("url", "")

        table.add_row(
            lib["name"],
            lib.get("source", "auto"),
            lib.get("version", "latest"),
            repo_url[:50] + "..." if len(repo_url) > 50 else repo_url,
            lib.get("description", "")[:60] + "..." if len(lib.get("description", "")) > 60 else lib.get("description", ""),
        )

    console.print(table)


@preinstall.command("run")
@click.option("--group", "-g", help="Group to install (default: all)")
@click.option("--force", "-f", is_flag=True, help="Force re-install even if exists")
@click.option("--concurrent", "-c", default=3, help="Max concurrent installations")
@click.option("--config", help="Custom config file path")
@click.pass_context
def preinstall_run(ctx, group, force, concurrent, config):
    """Run pre-installation of libraries."""
    settings = Settings()
    manager = PreinstallManager(settings)
    if config:
        manager.config_path = Path(config)

    console.print(f"[bold]Starting pre-install{' for group: ' + group if group else ' (all)'}[/bold]")

    # Simple progress without spinner to avoid Windows encoding issues
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Installing libraries...", total=None)

        async def run():
            summary = await manager.install_group(group, force, concurrent)
            return summary

        summary = asyncio.run(run())
        progress.update(task, completed=True)

    # Print summary
    console.print(Panel(
        f"[green]Total:[/green] {summary.total}\n"
        f"[green]Successful:[/green] {summary.successful}\n"
        f"[red]Failed:[/red] {summary.failed}\n"
        f"[green]Total Chunks:[/green] {summary.total_chunks:,}\n"
        f"[green]Total Size:[/green] {summary.total_size_bytes / 1024 / 1024:.1f} MB\n"
        f"[green]Duration:[/green] {summary.duration:.1f}s",
        title="Pre-install Complete",
        border_style="green" if summary.failed == 0 else "yellow",
    ))

    # Show failed
    if summary.failed > 0:
        console.print("\n[red]Failed installations:[/red]")
        for r in summary.results:
            if not r.success:
                console.print(f"  [red]{r.library}@{r.version}: {r.error}[/red]")


@preinstall.command("stats")
@click.pass_context
def preinstall_stats(ctx):
    """Show compression storage statistics."""
    manager = PreinstallManager(Settings())
    stats = manager.get_compression_stats()

    console.print(Panel(
        f"[green]Files:[/green] {stats['library_count']}\n"
        f"[green]Original Size:[/green] {stats['total_original_size'] / 1024 / 1024:.1f} MB\n"
        f"[green]Compressed Size:[/green] {stats['total_compressed_size'] / 1024 / 1024:.1f} MB\n"
        f"[green]Ratio:[/green] {stats['compression_ratio']:.2%}",
        title="Smart Storage Stats",
        border_style="blue",
    ))

    if stats["libraries"]:
        table = Table(title="Stored Files")
        table.add_column("Library", style="cyan")
        table.add_column("Version", style="magenta")
        table.add_column("Original", style="yellow", justify="right")
        table.add_column("Compressed", style="green", justify="right")
        table.add_column("Algorithm", style="magenta")

        for lib in stats["libraries"]:
            table.add_row(
                lib["name"],
                lib["version"],
                f"{lib['original_size'] / 1024:.1f} KB",
                f"{lib['compressed_size'] / 1024:.1f} KB",
                f"{lib['algorithm']} (level {lib['level']})",
            )
        console.print(table)


@preinstall.command("clean")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation")
@click.pass_context
def preinstall_clean(ctx, yes):
    """Clean all stored library metadata files."""
    if not yes:
        confirm = click.confirm("Remove ALL stored library files?")
        if not confirm:
            console.print("[yellow]Cancelled.[/yellow]")
            return

    manager = PreinstallManager(Settings())
    stats = manager.get_compression_stats()
    count = 0

    for lib in stats["libraries"]:
        rel_path = Path(f"libraries/{lib['name']}@{lib['version']}.json")
        if manager.storage.delete(rel_path):
            count += 1

    console.print(f"[green]Removed {count} library files[/green]")


def main():
    """Entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()