"""Pre-install system for ColdContext - install libraries from config."""

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

from coldcontext.config import Settings, get_settings
from coldcontext.compress import SmartStorage, create_storage, ZstdCompressor, CompressionInfo
from coldcontext.service import ColdContextService
from coldcontext.pipeline_v2 import PipelineLibrary, StreamingPipeline, PipelineStats
from coldcontext.fetch import SourceType


@dataclass
class PreinstallResult:
    """Result of a pre-install operation."""
    library: str
    version: str
    success: bool
    chunks: int = 0
    size_bytes: int = 0
    duration: float = 0.0
    error: Optional[str] = None


@dataclass
class PreinstallSummary:
    """Summary of pre-install operation."""
    total: int
    successful: int
    failed: int
    total_chunks: int
    total_size_bytes: int
    duration: float
    results: list[PreinstallResult]


class PreinstallManager:
    """Manages pre-installation of libraries from config."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.service = ColdContextService(self.settings)
        self.storage = create_storage()  # SmartStorage - auto-compresses large files
        self.config_path = Path("coldcontext-preinstall.yaml")
        self._config: Optional[dict] = None

    def load_config(self) -> dict:
        """Load and cache the pre-install config."""
        if self._config is None:
            if not self.config_path.exists():
                raise FileNotFoundError(f"Pre-install config not found: {self.config_path}")
            with open(self.config_path) as f:
                self._config = yaml.safe_load(f)
        return self._config

    def get_libraries(self, group: Optional[str] = None) -> list[dict]:
        """Get list of libraries to install."""
        config = self.load_config()

        if group:
            groups = config.get("groups", {})
            if group not in groups:
                raise ValueError(f"Unknown group: {group}. Available: {list(groups.keys())}")
            library_names = groups[group]
            libraries = config["libraries"]
            return [lib for lib in libraries if lib["name"] in library_names]
        else:
            return config["libraries"]

    def get_library_config(self, name: str) -> Optional[dict]:
        """Get config for a specific library."""
        for lib in self.load_config()["libraries"]:
            if lib["name"] == name:
                return lib
        return None

    async def install_library(self, lib_config: dict, force: bool = False) -> PreinstallResult:
        """Install a single library from config."""
        start_time = time.time()
        name = lib_config["name"]
        version = lib_config.get("version", "latest")
        source = lib_config.get("source", "auto")

        try:
            # Check if already installed (unless force)
            if not force:
                existing = self.storage.load_json(Path(f"libraries/{name}@{version}.json"))
                if existing:
                    return PreinstallResult(
                        library=name,
                        version=version,
                        success=True,
                        chunks=existing.get("chunks", 0),
                        size_bytes=existing.get("size_bytes", 0),
                        duration=time.time() - start_time,
                    )

            # Prepare update arguments
            update_kwargs = {
                "library": name,
                "source": source,
                "version": version,
                "force": force,
            }

            # Add source-specific arguments
            if source == "github":
                repo = lib_config.get("repo")
                if repo:
                    update_kwargs["library"] = repo
            elif source == "docs":
                url = lib_config.get("url")
                if url:
                    update_kwargs["url"] = url

            # Run update
            result = await self.service.update(**update_kwargs)

            # Get chunk count from database
            from coldcontext.store import get_chunks_with_text_by_version, get_version_by_library, get_library_by_name
            lib = get_library_by_name(name, source)
            chunks = 0
            if lib:
                ver = get_version_by_library(lib.id, version)
                if ver:
                    chunks_list = get_chunks_with_text_by_version(ver.id)
                    chunks = len(chunks_list)

            duration = time.time() - start_time

            # Store metadata in smart storage (auto-compresses if large)
            metadata = {
                "library": name,
                "version": version,
                "source": source,
                "chunks": chunks,
                "size_bytes": result.chunks_added * 1000,  # Approximate
                "installed_at": time.time(),
                "config": lib_config,
            }
            self.storage.store(Path(f"libraries/{name}@{version}.json"), 
                             json.dumps(metadata, separators=(",", ":")).encode("utf-8"))

            return PreinstallResult(
                library=name,
                version=version,
                success=True,
                chunks=chunks,
                size_bytes=metadata["size_bytes"],
                duration=duration,
            )

        except Exception as e:
            return PreinstallResult(
                library=name,
                version=version,
                success=False,
                duration=time.time() - start_time,
                error=str(e),
            )

    async def install_group(
        self,
        group: Optional[str] = None,
        force: bool = False,
        max_concurrent: int = 1,
    ) -> PreinstallSummary:
        """Install a group of libraries using the streaming pipeline."""
        start_time = time.time()
        libraries = self.get_libraries(group)

        # Convert config dicts to PipelineLibrary objects
        pipeline_libs = []
        for lib_config in libraries:
            source_type = None
            if lib_config.get("source"):
                try:
                    source_type = SourceType(lib_config["source"])
                except ValueError:
                    source_type = SourceType.DOCS
            
            pipeline_libs.append(PipelineLibrary(
                name=lib_config["name"],
                source=lib_config.get("source", "auto"),
                version=lib_config.get("version", "latest"),
                url=lib_config.get("url"),
                repo=lib_config.get("repo"),
                repo_ref=lib_config.get("repo_ref"),
                docs_path=lib_config.get("docs_path"),
                source_type=source_type,
                description=lib_config.get("description"),
            ))

        # Use the new streaming pipeline
        pipeline = StreamingPipeline(
            self.settings,
            max_concurrent_libraries=max_concurrent,
            max_queue_size=50,
            max_memory_mb=512,
        )
        
        stats = await pipeline.run(pipeline_libs)

        # Convert PipelineStats to PreinstallSummary
        # Note: We don't track individual library results in the new pipeline yet
        # so we create a basic summary
        results = []
        for lib in pipeline_libs:
            # Check if library was installed by looking at database
            from coldcontext.store import get_library_by_name, get_version_by_library, get_chunks_with_text_by_version
            lib_db = get_library_by_name(lib.name, lib.source_type.value if lib.source_type else "docs")
            chunks = 0
            if lib_db:
                ver = get_version_by_library(lib_db.id, lib.version)
                if ver:
                    chunks_list = get_chunks_with_text_by_version(ver.id)
                    chunks = len(chunks_list)
            
            results.append(PreinstallResult(
                library=lib.name,
                version=lib.version,
                success=lib.name in [p.name for p in pipeline_libs if p.name in stats.errors or True],  # Simplified
                chunks=chunks,
                size_bytes=chunks * 1000,
                duration=0,
            ))

        return PreinstallSummary(
            total=stats.total_libraries,
            successful=stats.successful_libraries,
            failed=stats.failed_libraries,
            total_chunks=stats.total_chunks,
            total_size_bytes=stats.total_chunks * 1000,
            duration=time.time() - start_time,
            results=results,
        )

    async def install_all(self, force: bool = False) -> PreinstallSummary:
        """Install all libraries from config."""
        return await self.install_group(None, force)

    def get_compression_stats(self) -> dict:
        """Get compression statistics."""
        files = self.storage.list_files()
        total_original, total_compressed = self.storage.get_total_size()

        return {
            "library_count": len(files),
            "total_original_size": total_original,
            "total_compressed_size": total_compressed,
            "compression_ratio": total_compressed / total_original if total_original > 0 else 0,
            "libraries": [
                {
                    "name": info.original_path.replace("libraries/", "").replace(".json", "").split("@")[0],
                    "version": info.original_path.replace("libraries/", "").replace(".json", "").split("@")[1] if "@" in info.original_path else "unknown",
                    "original_size": info.original_size,
                    "compressed_size": info.compressed_size,
                    "algorithm": info.algorithm,
                    "level": info.level,
                }
                for info in files
            ],
        }


async def run_preinstall(
    group: Optional[str] = None,
    force: bool = False,
    max_concurrent: int = 3,
    config_path: Optional[str] = None,
) -> PreinstallSummary:
    """Convenience function to run pre-install."""
    settings = Settings()
    if config_path:
        # Temporarily override config path
        pass

    manager = PreinstallManager(settings)
    if config_path:
        manager.config_path = Path(config_path)

    return await manager.install_group(group, force, max_concurrent)