"""ZStandard compression utilities for ColdContext.

Compression strategy:
- Files under 10MB: Store uncompressed (fast access)
- Files 10MB-100MB: Compress with zstd level 3 (balanced)
- Files over 100MB: Compress with zstd level 6 (better ratio)
- Total pre-installed size target: < 5GB
"""

import io
import json
import os
import zstandard as zstd
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

from coldcontext.config import get_settings


# Size thresholds (in bytes)
COMPRESS_THRESHOLD_SMALL = 10 * 1024 * 1024      # 10 MB - always uncompressed
COMPRESS_THRESHOLD_MEDIUM = 100 * 1024 * 1024    # 100 MB - level 3
COMPRESS_THRESHOLD_LARGE = 500 * 1024 * 1024     # 500 MB - level 6
MAX_TOTAL_SIZE = 5 * 1024 * 1024 * 1024          # 5 GB total limit


@dataclass
class CompressionInfo:
    """Metadata about a compressed/uncompressed file."""
    original_path: str
    compressed_path: Optional[str]
    original_size: int
    compressed_size: int
    algorithm: str  # "none", "zstd"
    level: int
    checksum: str  # SHA256 of original data

    @property
    def compression_ratio(self) -> float:
        if self.original_size == 0:
            return 0.0
        return self.compressed_size / self.original_size

    @property
    def is_compressed(self) -> bool:
        return self.algorithm != "none"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CompressionInfo":
        return cls(**data)


class ZstdCompressor:
    """ZStandard compressor with configurable level."""

    def __init__(self, level: int = 3):
        self.level = level
        self._compressor = zstd.ZstdCompressor(level=level)
        self._decompressor = zstd.ZstdDecompressor()

    def compress(self, data: bytes) -> bytes:
        """Compress bytes data."""
        return self._compressor.compress(data)

    def decompress(self, data: bytes) -> bytes:
        """Decompress bytes data."""
        return self._decompressor.decompress(data)

    def compress_file(self, src: Path, dst: Optional[Path] = None) -> Path:
        """Compress a file."""
        if dst is None:
            dst = src.with_suffix(src.suffix + ".zst")

        with open(src, "rb") as f_in:
            with open(dst, "wb") as f_out:
                self._compressor.copy_stream(f_in, f_out)

        return dst

    def decompress_file(self, src: Path, dst: Optional[Path] = None) -> Path:
        """Decompress a file."""
        if dst is None:
            dst = src.with_suffix("")  # Remove .zst

        with open(src, "rb") as f_in:
            with open(dst, "wb") as f_out:
                self._decompressor.copy_stream(f_in, f_out)

        return dst

    def compress_json(self, obj: Any) -> bytes:
        """Compress a JSON-serializable object."""
        json_bytes = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return self.compress(json_bytes)

    def decompress_json(self, data: bytes) -> Any:
        """Decompress to JSON object."""
        json_bytes = self.decompress(data)
        return json.loads(json_bytes.decode("utf-8"))


def get_compression_level(size: int) -> tuple[str, int]:
    """Determine compression algorithm and level based on file size."""
    if size < COMPRESS_THRESHOLD_SMALL:
        return "none", 0
    elif size < COMPRESS_THRESHOLD_MEDIUM:
        return "zstd", 3
    elif size < COMPRESS_THRESHOLD_LARGE:
        return "zstd", 6
    else:
        return "zstd", 9


def should_compress(size: int) -> bool:
    """Check if a file should be compressed based on size."""
    return size >= COMPRESS_THRESHOLD_SMALL


class SmartStorage:
    """Smart storage that automatically compresses large files."""

    def __init__(self, base_dir: Optional[Path] = None):
        settings = get_settings()
        self.base_dir = base_dir or (settings.data_dir / "storage")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir = self.base_dir / ".metadata"
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.compressors = {
            3: zstd.ZstdCompressor(level=3),
            6: zstd.ZstdCompressor(level=6),
            9: zstd.ZstdCompressor(level=9),
        }
        self._decompressor = zstd.ZstdDecompressor()

    def _metadata_path(self, rel_path: Path) -> Path:
        """Get metadata file path for a stored file."""
        safe_name = str(rel_path).replace("/", "_").replace("\\", "_")
        return self.metadata_dir / f"{safe_name}.meta.json"

    def _compute_checksum(self, data: bytes) -> str:
        """Compute SHA256 checksum."""
        import hashlib
        return hashlib.sha256(data).hexdigest()

    def _save_metadata(self, rel_path: Path, info: CompressionInfo):
        """Save compression metadata."""
        meta_path = self._metadata_path(rel_path)
        meta_path.write_text(json.dumps(info.to_dict(), indent=2))

    def _load_metadata(self, rel_path: Path) -> Optional[CompressionInfo]:
        """Load compression metadata."""
        meta_path = self._metadata_path(rel_path)
        if not meta_path.exists():
            return None
        data = json.loads(meta_path.read_text())
        return CompressionInfo.from_dict(data)

    def store(self, rel_path: Union[str, Path], data: bytes) -> CompressionInfo:
        """Store data with smart compression."""
        if isinstance(rel_path, str):
            rel_path = Path(rel_path)

        full_path = self.base_dir / rel_path
        full_path.parent.mkdir(parents=True, exist_ok=True)

        size = len(data)
        algorithm, level = get_compression_level(size)

        if algorithm == "none":
            # Store uncompressed
            full_path.write_bytes(data)
            compressed_size = size
        else:
            # Compress and store
            compressor = self.compressors[level]
            compressed = compressor.compress(data)
            full_path.write_bytes(compressed)
            compressed_size = len(compressed)

        info = CompressionInfo(
            original_path=str(rel_path),
            compressed_path=str(rel_path) + (".zst" if algorithm != "none" else ""),
            original_size=size,
            compressed_size=compressed_size,
            algorithm=algorithm,
            level=level,
            checksum=self._compute_checksum(data),
        )

        self._save_metadata(rel_path, info)
        return info

    def load(self, rel_path: Union[str, Path]) -> Optional[bytes]:
        """Load data, automatically decompressing if needed."""
        if isinstance(rel_path, str):
            rel_path = Path(rel_path)

        full_path = self.base_dir / rel_path
        if not full_path.exists():
            # Try with .zst suffix
            zst_path = full_path.with_suffix(full_path.suffix + ".zst")
            if zst_path.exists():
                full_path = zst_path
            else:
                return None

        # Load metadata to determine compression
        info = self._load_metadata(rel_path)

        data = full_path.read_bytes()

        if info and info.algorithm == "zstd":
            return self._decompressor.decompress(data)
        else:
            return data

    def load_json(self, rel_path: Union[str, Path]) -> Optional[Any]:
        """Load JSON data."""
        data = self.load(rel_path)
        if data is None:
            return None
        return json.loads(data.decode("utf-8"))

    def exists(self, rel_path: Union[str, Path]) -> bool:
        """Check if file exists."""
        if isinstance(rel_path, str):
            rel_path = Path(rel_path)
        full_path = self.base_dir / rel_path
        if full_path.exists():
            return True
        zst_path = full_path.with_suffix(full_path.suffix + ".zst")
        return zst_path.exists()

    def delete(self, rel_path: Union[str, Path]) -> bool:
        """Delete stored file and metadata."""
        if isinstance(rel_path, str):
            rel_path = Path(rel_path)

        full_path = self.base_dir / rel_path
        deleted = False

        if full_path.exists():
            full_path.unlink()
            deleted = True

        zst_path = full_path.with_suffix(full_path.suffix + ".zst")
        if zst_path.exists():
            zst_path.unlink()
            deleted = True

        meta_path = self._metadata_path(rel_path)
        if meta_path.exists():
            meta_path.unlink()

        return deleted

    def get_info(self, rel_path: Union[str, Path]) -> Optional[CompressionInfo]:
        """Get compression info for a file."""
        if isinstance(rel_path, str):
            rel_path = Path(rel_path)
        return self._load_metadata(rel_path)

    def list_files(self) -> list[CompressionInfo]:
        """List all stored files with metadata."""
        results = []
        for meta_path in self.metadata_dir.glob("*.meta.json"):
            info = CompressionInfo.from_dict(json.loads(meta_path.read_text()))
            results.append(info)
        return results

    def get_total_size(self) -> tuple[int, int]:
        """Get total original and compressed sizes."""
        total_original = 0
        total_compressed = 0
        for info in self.list_files():
            total_original += info.original_size
            total_compressed += info.compressed_size
        return total_original, total_compressed

    def get_remaining_space(self) -> int:
        """Get remaining space under 5GB limit."""
        _, compressed = self.get_total_size()
        return max(0, MAX_TOTAL_SIZE - compressed)

    def can_store(self, size: int) -> bool:
        """Check if we can store a file of given size."""
        _, compressed = self.get_total_size()
        algorithm, level = get_compression_level(size)
        if algorithm == "none":
            estimated = size
        else:
            # Estimate compression ratio (conservative)
            estimated = size * 0.3
        return (compressed + estimated) <= MAX_TOTAL_SIZE


def create_smart_storage(base_dir: Optional[Path] = None) -> SmartStorage:
    """Create a SmartStorage instance."""
    return SmartStorage(base_dir)


# Legacy compatibility
class CompressedStorage:
    """Legacy compressed storage (always compresses)."""

    def __init__(self, base_dir: Optional[Path] = None):
        settings = get_settings()
        self.base_dir = base_dir or (settings.data_dir / "compressed")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.compressor = ZstdCompressor()

    def _library_path(self, library_name: str, version: str) -> Path:
        safe_name = library_name.replace("/", "_").replace(":", "_")
        return self.base_dir / f"{safe_name}@{version}.zst"

    def save_library(self, library_name: str, version: str, data: dict) -> Path:
        path = self._library_path(library_name, version)
        compressed = self.compressor.compress_json(data)
        path.write_bytes(compressed)
        return path

    def load_library(self, library_name: str, version: str) -> Optional[dict]:
        path = self._library_path(library_name, version)
        if not path.exists():
            return None
        compressed = path.read_bytes()
        return self.compressor.decompress_json(compressed)

    def delete_library(self, library_name: str, version: str) -> bool:
        path = self._library_path(library_name, version)
        if path.exists():
            path.unlink()
            return True
        return False

    def list_libraries(self) -> list[tuple[str, str, int]]:
        results = []
        for path in self.base_dir.glob("*.zst"):
            name = path.stem
            if "@" in name:
                lib_name, version = name.rsplit("@", 1)
                size = path.stat().st_size
                results.append((lib_name, version, size))
        return results

    def get_total_size(self) -> int:
        return sum(p.stat().st_size for p in self.base_dir.glob("*.zst"))

    def compress_database(self, db_path: Path) -> Path:
        compressed_path = db_path.with_suffix(db_path.suffix + ".zst")
        return self.compressor.compress_file(db_path, compressed_path)

    def decompress_database(self, compressed_path: Path, db_path: Path) -> Path:
        return self.compressor.decompress_file(compressed_path, db_path)


def create_storage(base_dir: Optional[Path] = None) -> SmartStorage:
    """Create a SmartStorage instance (new default)."""
    return SmartStorage(base_dir)


def create_compressor(level: int = 3) -> ZstdCompressor:
    """Create a ZstdCompressor with the given level."""
    return ZstdCompressor(level=level)