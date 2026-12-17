"""Performance optimization utilities for ColdContext.

Supports Python 3.14+ free-threading when available.
"""

import asyncio
import concurrent.futures
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, List, Optional, TypeVar, Awaitable

# Try to detect free-threading support (Python 3.13+)
try:
    # Python 3.13+ has sys._is_gil_enabled()
    HAS_FREE_THREADING = not sys._is_gil_enabled()
except AttributeError:
    # Python < 3.13 or free-threading not available
    HAS_FREE_THREADING = False

# Thread-local storage for executors
_thread_local = threading.local()

T = TypeVar("T")


@dataclass
class PerformanceConfig:
    """Configuration for performance optimization."""
    # Parallelism - balanced for speed and low memory
    max_chunk_workers: int = 2
    max_embed_workers: int = 1
    max_fetch_concurrent: int = 8
    max_db_workers: int = 1

    # Batching
    embed_batch_size: int = 32
    chunk_batch_size: int = 50
    db_batch_size: int = 500

    # Memory - limit to 1GB
    max_memory_mb: int = 1024
    enable_mmap: bool = True

    # Free-threading optimizations
    use_free_threading: bool = HAS_FREE_THREADING

    @classmethod
    def from_settings(cls, settings) -> "PerformanceConfig":
        """Create config from settings."""
        return cls(
            max_chunk_workers=2,
            max_embed_workers=1,
            max_fetch_concurrent=8,
            max_db_workers=1,
            embed_batch_size=getattr(settings, "embed_batch_size", 32),
        )


@lru_cache(maxsize=1)
def get_performance_config() -> PerformanceConfig:
    """Get global performance config."""
    from coldcontext.config import get_settings
    return PerformanceConfig.from_settings(get_settings())


# Executor management
def get_chunk_executor() -> ThreadPoolExecutor:
    """Get or create thread pool for chunking."""
    if not hasattr(_thread_local, "chunk_executor"):
        config = get_performance_config()
        _thread_local.chunk_executor = ThreadPoolExecutor(
            max_workers=config.max_chunk_workers,
            thread_name_prefix="chunk-"
        )
    return _thread_local.chunk_executor


def get_embed_executor() -> ThreadPoolExecutor:
    """Get or create thread pool for embedding."""
    if not hasattr(_thread_local, "embed_executor"):
        config = get_performance_config()
        _thread_local.embed_executor = ThreadPoolExecutor(
            max_workers=config.max_embed_workers,
            thread_name_prefix="embed-"
        )
    return _thread_local.embed_executor


def get_db_executor() -> ThreadPoolExecutor:
    """Get or create thread pool for DB operations."""
    if not hasattr(_thread_local, "db_executor"):
        config = get_performance_config()
        _thread_local.db_executor = ThreadPoolExecutor(
            max_workers=config.max_db_workers,
            thread_name_prefix="db-"
        )
    return _thread_local.db_executor


def shutdown_executors():
    """Shutdown all thread pools."""
    for attr in ["chunk_executor", "embed_executor", "db_executor"]:
        if hasattr(_thread_local, attr):
            executor = getattr(_thread_local, attr)
            executor.shutdown(wait=True)
            delattr(_thread_local, attr)


# Parallel processing utilities
async def run_in_executor(
    func: Callable[..., T],
    *args,
    executor: Optional[ThreadPoolExecutor] = None,
    **kwargs
) -> T:
    """Run a blocking function in a thread pool."""
    loop = asyncio.get_running_loop()
    if executor is None:
        executor = get_chunk_executor()
    return await loop.run_in_executor(executor, lambda: func(*args, **kwargs))


async def parallel_map(
    func: Callable[[Any], T],
    items: List[Any],
    max_workers: Optional[int] = None,
    chunk_size: int = 1,
) -> List[T]:
    """Map a function over items in parallel using thread pool."""
    config = get_performance_config()
    max_workers = max_workers or config.max_chunk_workers
    
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Use asyncio.gather with executor for true parallelism
        if HAS_FREE_THREADING:
            # With free-threading, we can use native threading
            tasks = [
                loop.run_in_executor(executor, func, item)
                for item in items
            ]
        else:
            # Without free-threading, batch to reduce overhead
            tasks = [
                loop.run_in_executor(executor, func, item)
                for item in items
            ]
        return await asyncio.gather(*tasks)


async def parallel_map_async(
    func: Callable[[Any], Awaitable[T]],
    items: List[Any],
    max_concurrent: Optional[int] = None,
) -> List[T]:
    """Map an async function over items with concurrency limit."""
    config = get_performance_config()
    max_concurrent = max_concurrent or config.max_fetch_concurrent
    
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def bounded_func(item):
        async with semaphore:
            return await func(item)
    
    tasks = [bounded_func(item) for item in items]
    return await asyncio.gather(*tasks)


# Optimized batching
def batch_iter(items: List[Any], batch_size: int):
    """Yield batches of items."""
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


async def process_batches_async(
    items: List[Any],
    process_func: Callable[[List[Any]], Awaitable[List[T]]],
    batch_size: Optional[int] = None,
    max_concurrent: Optional[int] = None,
) -> List[T]:
    """Process items in batches with controlled concurrency."""
    config = get_performance_config()
    batch_size = batch_size or config.chunk_batch_size
    max_concurrent = max_concurrent or config.max_chunk_workers
    
    batches = list(batch_iter(items, batch_size))
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def process_batch(batch):
        async with semaphore:
            return await process_func(batch)
    
    tasks = [process_batch(batch) for batch in batches]
    results = await asyncio.gather(*tasks)
    
    # Flatten results
    return [item for batch_result in results for item in batch_result]


# Memory-efficient streaming
class StreamProcessor:
    """Process large datasets in streaming fashion to limit memory."""
    
    def __init__(self, max_memory_mb: int = 1024):
        self.max_memory_mb = max_memory_mb
        self._current_memory = 0
    
    def estimate_size(self, item: Any) -> int:
        """Estimate memory size of item in bytes."""
        import sys
        return sys.getsizeof(item)
    
    async def process_stream(
        self,
        async_iter,
        process_func: Callable[[Any], Awaitable[T]],
        batch_size: int = 100,
    ) -> List[T]:
        """Process async iterator in memory-bounded batches."""
        batch = []
        results = []
        
        async for item in async_iter:
            batch.append(item)
            self._current_memory += self.estimate_size(item)
            
            if len(batch) >= batch_size or self._current_memory > self.max_memory_mb * 1024 * 1024:
                batch_results = await process_func(batch)
                results.extend(batch_results)
                batch = []
                self._current_memory = 0
        
        if batch:
            batch_results = await process_func(batch)
            results.extend(batch_results)
        
        return results


# LanceDB optimization
class LanceDBBatchWriter:
    """Optimized batch writer for LanceDB."""
    
    def __init__(self, table, batch_size: int = 1000):
        self.table = table
        self.batch_size = batch_size
        self._buffer = []
        self._buffer_lock = asyncio.Lock()
    
    async def add(self, record: dict):
        """Add record to buffer, flush when full."""
        async with self._buffer_lock:
            self._buffer.append(record)
            if len(self._buffer) >= self.batch_size:
                await self.flush()
    
    async def flush(self):
        """Flush buffer to LanceDB."""
        async with self._buffer_lock:
            if not self._buffer:
                return
            
            # Convert to list for batch insert
            records = self._buffer
            self._buffer = []
            
            # Use thread pool for LanceDB write (blocking)
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                get_db_executor(),
                lambda: self.table.add(records)
            )
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.flush()


# SQLite optimization
class SQLiteBatchWriter:
    """Optimized batch writer for SQLite with WAL."""
    
    def __init__(self, connection, batch_size: int = 500):
        self.conn = connection
        self.batch_size = batch_size
        self._buffer = []
    
    def add(self, sql: str, params: tuple):
        """Add statement to buffer."""
        self._buffer.append((sql, params))
        if len(self._buffer) >= self.batch_size:
            self.flush()
    
    def flush(self):
        """Execute buffered statements."""
        if not self._buffer:
            return
        
        self.conn.execute("BEGIN TRANSACTION")
        try:
            for sql, params in self._buffer:
                self.conn.execute(sql, params)
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        finally:
            self._buffer.clear()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.flush()


# Free-threading utilities
def is_free_threaded() -> bool:
    """Check if running with free-threading enabled."""
    return HAS_FREE_THREADING


def get_optimal_worker_count() -> int:
    """Get optimal worker count based on free-threading availability."""
    cpu_count = os.cpu_count() or 4
    if HAS_FREE_THREADING:
        # With free-threading, we can use more threads effectively
        return cpu_count * 2
    else:
        # Without free-threading, limit to avoid GIL contention
        return min(cpu_count, 8)


# Async lock for free-threading compatibility
class AsyncLock:
    """Async lock that works with both free-threaded and GIL builds."""
    
    def __init__(self):
        self._lock = asyncio.Lock()
        self._thread_lock = threading.Lock() if HAS_FREE_THREADING else None
    
    async def __aenter__(self):
        await self._lock.__aenter__()
        if self._thread_lock:
            self._thread_lock.acquire()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._thread_lock:
            self._thread_lock.release()
        await self._lock.__aexit__(exc_type, exc_val, exc_tb)


# Performance monitoring
@dataclass
class PerformanceMetrics:
    """Track performance metrics."""
    total_time: float = 0.0
    db_time: float = 0.0
    embed_time: float = 0.0
    fetch_time: float = 0.0
    chunk_time: float = 0.0
    items_processed: int = 0
    errors: int = 0


class PerformanceTimer:
    """Context manager for timing operations."""
    
    def __init__(self, metrics: PerformanceMetrics, attr: str):
        self.metrics = metrics
        self.attr = attr
        self.start = 0.0
    
    def __enter__(self):
        import time
        self.start = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        import time
        elapsed = time.perf_counter() - self.start
        setattr(self.metrics, self.attr, getattr(self.metrics, self.attr) + elapsed)


def get_performance_summary(metrics: PerformanceMetrics) -> dict:
    """Get performance summary."""
    return {
        "total_time": metrics.total_time,
        "db_time": metrics.db_time,
        "embed_time": metrics.embed_time,
        "fetch_time": metrics.fetch_time,
        "chunk_time": metrics.chunk_time,
        "items_processed": metrics.items_processed,
        "errors": metrics.errors,
        "items_per_second": metrics.items_processed / metrics.total_time if metrics.total_time > 0 else 0,
        "free_threading": HAS_FREE_THREADING,
    }


# Initialize performance config on import
_config = get_performance_config()