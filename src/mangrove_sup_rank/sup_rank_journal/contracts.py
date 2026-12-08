"""Contracts for SHA-256 hash-chained ranking journal and atomic export receipts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class JournalEntry:
    """Immutable hash-chained journal record of a ranking decision."""

    seq: int
    entry_id: str
    request_id: str
    policy_version: int
    config_hash: str
    prev_hash: str
    entry_hash: str
    created_utc: str
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "entry_id": self.entry_id,
            "request_id": self.request_id,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "created_utc": self.created_utc,
            "payload": dict(self.payload),
        }


@dataclass(frozen=True)
class ChainVerificationReport:
    """Result of verifying hash linkage and digest integrity across all journal entries."""

    valid: bool
    total_entries: int
    tampered_indices: tuple[int, ...]
    failure_reasons: tuple[str, ...]
    head_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "total_entries": self.total_entries,
            "tampered_indices": list(self.tampered_indices),
            "failure_reasons": list(self.failure_reasons),
            "head_hash": self.head_hash,
        }


@dataclass(frozen=True)
class JournalExportReceipt:
    """Receipt returned after atomically exporting the ranking journal bundle."""

    export_path: str
    config_hash: str
    cache_hit: bool
    entry_count: int
    chain_valid: bool
    bundle_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "export_path": self.export_path,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "entry_count": self.entry_count,
            "chain_valid": self.chain_valid,
            "bundle_sha256": self.bundle_sha256,
        }
