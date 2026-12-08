"""SQLite WAL persistence with optimistic version locking and unwritable-path fallback."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class StalePolicyVersionError(RuntimeError):
    """Raised when a policy publish attempts to overwrite a newer committed version."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"STALE_POLICY_VERSION: expected version {expected_version}, "
            f"but active version is {actual_version}"
        )


def compute_config_hash(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 prefix for a policy payload."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted with trailing Z."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_write_json(target_path: Path, data: Any) -> Path:
    """Write JSON atomically via sibling temp file, fsync, and os.replace."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


@dataclass
class _InMemoryState:
    """Fallback store used when SQLite path cannot be opened or written."""

    active_version: int = 0
    versions: dict[int, dict[str, Any]] = field(default_factory=dict)
    journal_entries: list[dict[str, Any]] = field(default_factory=list)
    stage_cache: dict[str, dict[str, Any]] = field(default_factory=dict)


class MangroveVaultStore:
    """Dual-mode persistence backend: SQLite WAL primary with atomic JSON / memory fallback."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        raw_path = db_path or os.environ.get("SUP_VAULT_DB", "/tmp/mangrove_sup_vault.sqlite")
        self.db_path = Path(raw_path)
        self._lock = threading.RLock()
        self.backend_mode = "sqlite_wal"
        self.fallback_reason: str | None = None
        self._memory = _InMemoryState()
        self._json_fallback_path: Path | None = None
        self._init_storage()

    def _init_storage(self) -> None:
        with self._lock:
            try:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
                try:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                    conn.execute("PRAGMA busy_timeout=5000;")
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS policy_versions (
                            version INTEGER PRIMARY KEY,
                            policy_id TEXT NOT NULL,
                            config_hash TEXT NOT NULL,
                            payload_json TEXT NOT NULL,
                            note TEXT NOT NULL,
                            created_utc TEXT NOT NULL
                        );
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS active_policy (
                            slot INTEGER PRIMARY KEY CHECK (slot = 1),
                            version INTEGER NOT NULL,
                            config_hash TEXT NOT NULL,
                            updated_utc TEXT NOT NULL
                        );
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS journal_chain (
                            seq INTEGER PRIMARY KEY AUTOINCREMENT,
                            entry_id TEXT NOT NULL UNIQUE,
                            request_id TEXT NOT NULL,
                            policy_version INTEGER NOT NULL,
                            config_hash TEXT NOT NULL,
                            prev_hash TEXT NOT NULL,
                            entry_hash TEXT NOT NULL,
                            payload_json TEXT NOT NULL,
                            created_utc TEXT NOT NULL
                        );
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS stage_cache (
                            cache_key TEXT PRIMARY KEY,
                            stage_name TEXT NOT NULL,
                            config_hash TEXT NOT NULL,
                            value_json TEXT NOT NULL,
                            updated_utc TEXT NOT NULL
                        );
                        """
                    )
                finally:
                    conn.close()
                self.backend_mode = "sqlite_wal"
                self.fallback_reason = None
            except (OSError, sqlite3.Error) as exc:
                self.backend_mode = "memory_fallback"
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                candidate_json = Path(tempfile.gettempdir()) / f"mangrove_fallback_{os.getpid()}.json"
                self._json_fallback_path = candidate_json

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _flush_memory_fallback(self) -> None:
        if self._json_fallback_path is None:
            return
        snapshot = {
            "active_version": self._memory.active_version,
            "versions": {str(k): v for k, v in self._memory.versions.items()},
            "journal_entries": self._memory.journal_entries,
        }
        try:
            atomic_write_json(self._json_fallback_path, snapshot)
        except OSError:
            pass

    def ensure_seed_policy(self, policy_payload: dict[str, Any], note: str = "initial_seed") -> dict[str, Any]:
        """Seed initial policy version=1 if store has no active policy yet."""
        with self._lock:
            current = self.get_active_policy()
            if current is not None:
                return current
            return self.publish_policy(policy_payload, expected_version=0, note=note)

    def get_active_policy(self) -> dict[str, Any] | None:
        """Return currently active policy record or None if uninitialized."""
        with self._lock:
            if self.backend_mode != "sqlite_wal":
                ver = self._memory.active_version
                if ver <= 0 or ver not in self._memory.versions:
                    return None
                return dict(self._memory.versions[ver])
            try:
                conn = self._connect()
                try:
                    row = conn.execute(
                        """
                        SELECT pv.version, pv.policy_id, pv.config_hash, pv.payload_json, pv.note, pv.created_utc
                        FROM active_policy ap
                        JOIN policy_versions pv ON ap.version = pv.version
                        WHERE ap.slot = 1
                        """
                    ).fetchone()
                finally:
                    conn.close()
                if row is None:
                    return None
                return {
                    "version": int(row["version"]),
                    "policy_id": row["policy_id"],
                    "config_hash": row["config_hash"],
                    "payload": json.loads(row["payload_json"]),
                    "note": row["note"],
                    "created_utc": row["created_utc"],
                }
            except (OSError, sqlite3.Error) as exc:
                self.backend_mode = "memory_fallback"
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                return self.get_active_policy()

    def get_policy_version(self, version: int) -> dict[str, Any] | None:
        """Fetch a specific historical policy version."""
        with self._lock:
            if self.backend_mode != "sqlite_wal":
                rec = self._memory.versions.get(version)
                return dict(rec) if rec else None
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT version, policy_id, config_hash, payload_json, note, created_utc "
                    "FROM policy_versions WHERE version = ?",
                    (version,),
                ).fetchone()
            finally:
                conn.close()
            if row is None:
                return None
            return {
                "version": int(row["version"]),
                "policy_id": row["policy_id"],
                "config_hash": row["config_hash"],
                "payload": json.loads(row["payload_json"]),
                "note": row["note"],
                "created_utc": row["created_utc"],
            }

    def list_policy_versions(self) -> list[dict[str, Any]]:
        """List all policy versions in ascending order."""
        with self._lock:
            if self.backend_mode != "sqlite_wal":
                return [dict(self._memory.versions[v]) for v in sorted(self._memory.versions)]
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT version, policy_id, config_hash, payload_json, note, created_utc "
                    "FROM policy_versions ORDER BY version ASC"
                ).fetchall()
            finally:
                conn.close()
            return [
                {
                    "version": int(r["version"]),
                    "policy_id": r["policy_id"],
                    "config_hash": r["config_hash"],
                    "payload": json.loads(r["payload_json"]),
                    "note": r["note"],
                    "created_utc": r["created_utc"],
                }
                for r in rows
            ]

    def publish_policy(
        self,
        payload: dict[str, Any],
        expected_version: int,
        note: str = "policy_update",
    ) -> dict[str, Any]:
        """Publish a new policy version under BEGIN IMMEDIATE optimistic version lock."""
        with self._lock:
            clean_payload = dict(payload)
            policy_id = str(clean_payload.get("policy_id", "mangrove-sup-rank-default"))
            now = utc_now_iso()
            if self.backend_mode != "sqlite_wal":
                current_ver = self._memory.active_version
                if current_ver != expected_version:
                    raise StalePolicyVersionError(expected_version, current_ver)
                new_version = current_ver + 1
                clean_payload["version"] = new_version
                config_hash = compute_config_hash(clean_payload)
                rec = {
                    "version": new_version,
                    "policy_id": policy_id,
                    "config_hash": config_hash,
                    "payload": clean_payload,
                    "note": note,
                    "created_utc": now,
                }
                self._memory.versions[new_version] = rec
                self._memory.active_version = new_version
                self._flush_memory_fallback()
                return dict(rec)

            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute("SELECT version FROM active_policy WHERE slot = 1").fetchone()
                current_ver = int(row["version"]) if row is not None else 0
                if current_ver != expected_version:
                    conn.execute("ROLLBACK;")
                    raise StalePolicyVersionError(expected_version, current_ver)
                new_version = current_ver + 1
                clean_payload["version"] = new_version
                config_hash = compute_config_hash(clean_payload)
                payload_json = json.dumps(clean_payload, sort_keys=True, ensure_ascii=False)
                conn.execute(
                    """
                    INSERT INTO policy_versions(version, policy_id, config_hash, payload_json, note, created_utc)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (new_version, policy_id, config_hash, payload_json, note, now),
                )
                conn.execute(
                    """
                    INSERT INTO active_policy(slot, version, config_hash, updated_utc)
                    VALUES (1, ?, ?, ?)
                    ON CONFLICT(slot) DO UPDATE SET
                        version = excluded.version,
                        config_hash = excluded.config_hash,
                        updated_utc = excluded.updated_utc
                    """,
                    (new_version, config_hash, now),
                )
                conn.execute("COMMIT;")
                return {
                    "version": new_version,
                    "policy_id": policy_id,
                    "config_hash": config_hash,
                    "payload": clean_payload,
                    "note": note,
                    "created_utc": now,
                }
            except StalePolicyVersionError:
                raise
            except (OSError, sqlite3.Error) as exc:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                self.backend_mode = "memory_fallback"
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                return self.publish_policy(payload, expected_version=expected_version, note=note)
            finally:
                conn.close()

    def append_journal_entry(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Append a hash-chained ranking journal entry."""
        with self._lock:
            if self.backend_mode != "sqlite_wal":
                seq = len(self._memory.journal_entries) + 1
                stored = dict(entry)
                stored["seq"] = seq
                self._memory.journal_entries.append(stored)
                self._flush_memory_fallback()
                return stored
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                payload_json = json.dumps(entry["payload"], sort_keys=True, ensure_ascii=False)
                cur = conn.execute(
                    """
                    INSERT INTO journal_chain(
                        entry_id, request_id, policy_version, config_hash,
                        prev_hash, entry_hash, payload_json, created_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry["entry_id"],
                        entry["request_id"],
                        int(entry["policy_version"]),
                        entry["config_hash"],
                        entry["prev_hash"],
                        entry["entry_hash"],
                        payload_json,
                        entry["created_utc"],
                    ),
                )
                seq = int(cur.lastrowid)
                conn.execute("COMMIT;")
                stored = dict(entry)
                stored["seq"] = seq
                return stored
            except (OSError, sqlite3.Error) as exc:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                self.backend_mode = "memory_fallback"
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                return self.append_journal_entry(entry)
            finally:
                conn.close()

    def list_journal_entries(self) -> list[dict[str, Any]]:
        """Read all journal entries in sequence order."""
        with self._lock:
            if self.backend_mode != "sqlite_wal":
                return [dict(item) for item in self._memory.journal_entries]
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT seq, entry_id, request_id, policy_version, config_hash,
                           prev_hash, entry_hash, payload_json, created_utc
                    FROM journal_chain ORDER BY seq ASC
                    """
                ).fetchall()
            finally:
                conn.close()
            return [
                {
                    "seq": int(r["seq"]),
                    "entry_id": r["entry_id"],
                    "request_id": r["request_id"],
                    "policy_version": int(r["policy_version"]),
                    "config_hash": r["config_hash"],
                    "prev_hash": r["prev_hash"],
                    "entry_hash": r["entry_hash"],
                    "payload": json.loads(r["payload_json"]),
                    "created_utc": r["created_utc"],
                }
                for r in rows
            ]

    def get_cache(self, cache_key: str) -> dict[str, Any] | None:
        """Retrieve a cached stage output by composite key."""
        with self._lock:
            if self.backend_mode != "sqlite_wal":
                item = self._memory.stage_cache.get(cache_key)
                return dict(item) if item else None
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT value_json, config_hash, stage_name, updated_utc FROM stage_cache WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
            finally:
                conn.close()
            if row is None:
                return None
            return {
                "cache_key": cache_key,
                "stage_name": row["stage_name"],
                "config_hash": row["config_hash"],
                "value": json.loads(row["value_json"]),
                "updated_utc": row["updated_utc"],
            }

    def put_cache(self, cache_key: str, stage_name: str, config_hash: str, value: Any) -> None:
        """Store a cached stage output keyed by composite digest."""
        with self._lock:
            now = utc_now_iso()
            if self.backend_mode != "sqlite_wal":
                self._memory.stage_cache[cache_key] = {
                    "cache_key": cache_key,
                    "stage_name": stage_name,
                    "config_hash": config_hash,
                    "value": value,
                    "updated_utc": now,
                }
                return
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT INTO stage_cache(cache_key, stage_name, config_hash, value_json, updated_utc)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        config_hash = excluded.config_hash,
                        value_json = excluded.value_json,
                        updated_utc = excluded.updated_utc
                    """,
                    (cache_key, stage_name, config_hash, json.dumps(value, ensure_ascii=False), now),
                )
                conn.execute("COMMIT;")
            except (OSError, sqlite3.Error):
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
            finally:
                conn.close()
