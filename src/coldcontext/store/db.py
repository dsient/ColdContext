"""Database connection management with WAL mode and reentrant robust locking."""

import contextlib
import filelock
import sqlite3
import threading
from pathlib import Path
from typing import Generator, Optional

from coldcontext.config import get_settings


# Global lock for database operations (process-wide)
_db_lock = threading.RLock()
_connection_count = 0
_connection_lock = threading.Lock()

# Thread-local state for reentrant connection/lock sharing
_tls = threading.local()


def get_connection(db_path=None):
    if db_path is None:
        db_path = get_settings().db_path

    conn = sqlite3.connect(
        db_path,
        isolation_level=None,
        timeout=30.0,
        check_same_thread=False,
    )

    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA wal_autocheckpoint=1000")
    conn.execute("PRAGMA cache_size=-32768")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA mmap_size=268435456")
    conn.row_factory = sqlite3.Row

    global _connection_count
    with _connection_lock:
        _connection_count += 1

    return conn


@contextlib.contextmanager
def _reentrant_connection(db_path, lock_timeout):
    """Reentrant connection context: nested calls on the same thread share the outer connection and file lock."""
    if db_path is None:
        db_path = get_settings().db_path

    state = getattr(_tls, "state", None)
    if state is not None and state["path"] == str(db_path) and state["depth"] > 0:
        # Nested call on same thread - reuse connection, no new lock
        state["depth"] += 1
        try:
            yield state["conn"]
        finally:
            state["depth"] -= 1
        return

    # Outermost call on this thread
    with _db_lock:
        lock_path = str(db_path) + ".lock"
        file_lock = filelock.FileLock(lock_path, timeout=lock_timeout)
        acquired = False
        try:
            try:
                file_lock.acquire(timeout=lock_timeout)
                acquired = True
            except filelock.Timeout:
                raise TimeoutError(
                    f"Could not acquire database lock after {lock_timeout} seconds"
                )

            conn = get_connection(db_path)
            _tls.state = {
                "path": str(db_path),
                "depth": 1,
                "conn": conn,
                "file_lock": file_lock,
            }
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                _tls.state = None
                conn.close()
                try:
                    file_lock.release()
                except Exception:
                    pass
        finally:
            if acquired and getattr(_tls, "state", None) is None:
                try:
                    file_lock.release()
                except Exception:
                    pass


@contextlib.contextmanager
def locked_connection(db_path=None):
    with _reentrant_connection(db_path, 30) as conn:
        yield conn


@contextlib.contextmanager
def long_lived_connection(db_path=None):
    with _reentrant_connection(db_path, 120) as conn:
        yield conn


def get_connection_count():
    with _connection_lock:
        return _connection_count


def check_database_integrity(db_path=None):
    if db_path is None:
        db_path = get_settings().db_path

    conn = get_connection(db_path)
    try:
        cursor = conn.execute("PRAGMA integrity_check")
        result = cursor.fetchone()
        return result[0] == "ok"
    except Exception:
        return False
    finally:
        conn.close()


def repair_database(db_path=None):
    if db_path is None:
        db_path = get_settings().db_path

    backup_path = db_path.with_suffix('.sqlite.backup')

    conn = get_connection(db_path)
    backup_conn = None
    try:
        backup_conn = get_connection(backup_path)
        conn.backup(backup_conn)
    except Exception:
        if backup_conn:
            backup_conn.close()
        raise
    else:
        backup_conn.close()
    finally:
        conn.close()

    try:
        if db_path.exists():
            db_path.unlink()
        conn = get_connection(db_path)
        backup_conn = None
        try:
            backup_conn = get_connection(backup_path)
            backup_conn.backup(conn)
        except Exception:
            if backup_conn:
                backup_conn.close()
            raise
        else:
            backup_conn.close()
        finally:
            conn.close()
    except Exception:
        return False

    return check_database_integrity(db_path)


def init_database(db_path=None):
    if db_path is None:
        db_path = get_settings().db_path

    lock_path = Path(str(db_path) + ".lock")
    if lock_path.exists():
        try:
            lock_path.unlink()
        except OSError:
            pass

    if db_path.exists():
        if not check_database_integrity(db_path):
            print("Database corrupted, attempting repair...")
            if not repair_database(db_path):
                print("Repair failed, removing corrupted database...")
                db_path.unlink()

    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = get_connection(db_path)
    try:
        # Migrate legacy external-content FTS table (content=chunks) which was
        # invalid and caused SQLITE_CORRUPT on trigger updates/deletes.
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='chunks_fts'"
        ).fetchone()
        legacy_fts = bool(row) and "content=chunks" in (row["sql"] or "").replace(" ", "").replace("'", "").replace('"', "")
        if legacy_fts:
            for trig in (
                "chunks_ai", "chunks_ad", "chunks_au",
                "chunk_texts_ai", "chunk_texts_au", "chunk_texts_ad",
            ):
                conn.execute(f"DROP TRIGGER IF EXISTS {trig}")
            conn.execute("DROP TABLE chunks_fts")

        schema_path = Path(__file__).parent / "schema.sql"
        with open(schema_path) as f:
            schema = f.read()

        conn.executescript(schema)

        # Rebuild FTS index if it is empty but chunks exist (fresh migration)
        try:
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            if chunk_count > 0:
                fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
                if fts_count == 0:
                    conn.execute(
                        "INSERT INTO chunks_fts(rowid, title, content) "
                        "SELECT c.id, COALESCE(c.title, ''), ct.text "
                        "FROM chunks c JOIN chunk_texts ct ON c.id = ct.chunk_id"
                    )
        except Exception:
            pass

        conn.commit()
    except Exception as e:
        conn.rollback()
        raise
    finally:
        conn.close()


def checkpoint_database(db_path=None):
    if db_path is None:
        db_path = get_settings().db_path

    with locked_connection(db_path) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.commit()


def vacuum_database(db_path=None):
    if db_path is None:
        db_path = get_settings().db_path

    conn = get_connection(db_path)
    try:
        conn.execute("VACUUM")
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise
    finally:
        conn.close()