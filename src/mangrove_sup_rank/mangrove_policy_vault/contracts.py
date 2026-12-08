"""Data contracts for policy versioning, rollback, and config_hash cache invalidation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DOWNSTREAM_CACHE_TARGETS: tuple[str, ...] = (
    "channel_safety_ranker",
    "floodtide_rerank",
    "sup_rank_journal",
)


@dataclass(frozen=True)
class PolicySnapshot:
    """Immutable snapshot of the active mangrove ranking policy."""

    version: int
    policy_id: str
    config_hash: str
    payload: dict[str, Any]
    note: str
    created_utc: str
    backend_mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "policy_id": self.policy_id,
            "config_hash": self.config_hash,
            "note": self.note,
            "created_utc": self.created_utc,
            "backend_mode": self.backend_mode,
            "payload": dict(self.payload),
        }


@dataclass(frozen=True)
class InvalidationBroadcast:
    """Cache invalidation signal emitted whenever config_hash changes."""

    previous_config_hash: str | None
    new_config_hash: str
    policy_version: int
    invalidated_modules: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_config_hash": self.previous_config_hash,
            "new_config_hash": self.new_config_hash,
            "policy_version": self.policy_version,
            "invalidated_modules": list(self.invalidated_modules),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PolicyPublishResult:
    """Result of an optimistic-lock policy publish operation."""

    snapshot: PolicySnapshot
    invalidation: InvalidationBroadcast

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot": self.snapshot.to_dict(),
            "invalidation": self.invalidation.to_dict(),
        }


@dataclass(frozen=True)
class PolicyRollbackResult:
    """Result of rolling back to a historical policy snapshot as a new monotonic version."""

    restored_from_version: int
    snapshot: PolicySnapshot
    invalidation: InvalidationBroadcast

    def to_dict(self) -> dict[str, Any]:
        return {
            "restored_from_version": self.restored_from_version,
            "snapshot": self.snapshot.to_dict(),
            "invalidation": self.invalidation.to_dict(),
        }
