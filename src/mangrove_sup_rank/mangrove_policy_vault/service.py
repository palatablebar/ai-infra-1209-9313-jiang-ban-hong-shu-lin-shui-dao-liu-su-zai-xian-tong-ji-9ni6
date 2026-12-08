"""Policy validation, optimistic-lock publish/rollback, and config_hash broadcast."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mangrove_sup_rank.mangrove_db import MangroveVaultStore, StalePolicyVersionError

from .contracts import (
    DOWNSTREAM_CACHE_TARGETS,
    InvalidationBroadcast,
    PolicyPublishResult,
    PolicyRollbackResult,
    PolicySnapshot,
)


def _parse_iso(ts: str) -> float:
    norm = ts.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def validate_policy_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate policy schema, flow-band quota positivity, calibration, and hazard windows."""
    if not isinstance(payload, dict):
        raise ValueError("POLICY_PAYLOAD_NOT_OBJECT")

    clean = json.loads(json.dumps(payload))
    slate_size = int(clean.get("slate_size", 6))
    if slate_size < 1 or slate_size > 50:
        raise ValueError(f"INVALID_SLATE_SIZE:{slate_size}")
    clean["slate_size"] = slate_size

    quotas = clean.get("flow_band_quotas")
    if not isinstance(quotas, dict) or not quotas:
        raise ValueError("MISSING_FLOW_BAND_QUOTAS")
    total_q = 0.0
    for band, share in quotas.items():
        val = float(share)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"INVALID_QUOTA_SHARE:{band}")
        total_q += val
    if total_q <= 0.0:
        raise ValueError("ZERO_TOTAL_FLOW_BAND_QUOTA")

    cal = clean.get("calibration") or {}
    temp = float(cal.get("temperature", 1.65))
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError("INVALID_TEMPERATURE")
    ood_thr = float(cal.get("ood_energy_threshold", 6.5))
    if not math.isfinite(ood_thr):
        raise ValueError("INVALID_OOD_ENERGY_THRESHOLD")

    windows = clean.get("hazard_windows") or []
    if not isinstance(windows, list):
        raise ValueError("HAZARD_WINDOWS_NOT_LIST")
    for w in windows:
        if not isinstance(w, dict):
            raise ValueError("HAZARD_WINDOW_NOT_OBJECT")
        creek_id = str(w.get("creek_id", "")).strip()
        if not creek_id:
            raise ValueError("HAZARD_WINDOW_MISSING_CREEK_ID")
        start_s = _parse_iso(str(w.get("start_utc", "")))
        end_s = _parse_iso(str(w.get("end_utc", "")))
        if end_s <= start_s:
            raise ValueError(f"INVALID_HALF_OPEN_WINDOW:{w.get('window_id', creek_id)}")

    return clean


def load_policy_file(path: str | Path) -> dict[str, Any]:
    """Load and validate a policy JSON file from disk."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_policy_payload(raw)


def _to_snapshot(record: dict[str, Any], backend_mode: str) -> PolicySnapshot:
    return PolicySnapshot(
        version=int(record["version"]),
        policy_id=str(record["policy_id"]),
        config_hash=str(record["config_hash"]),
        payload=dict(record["payload"]),
        note=str(record["note"]),
        created_utc=str(record["created_utc"]),
        backend_mode=backend_mode,
    )


def ensure_vault_seeded(
    store: MangroveVaultStore,
    default_policy_path: str | Path | None = None,
    fallback_payload: dict[str, Any] | None = None,
) -> PolicySnapshot:
    """Ensure the vault contains at least version=1 of the ranking policy."""
    existing = store.get_active_policy()
    if existing is not None:
        return _to_snapshot(existing, store.backend_mode)
    if default_policy_path is not None and Path(default_policy_path).is_file():
        payload = load_policy_file(default_policy_path)
    elif fallback_payload is not None:
        payload = validate_policy_payload(fallback_payload)
    else:
        raise ValueError("NO_SEED_POLICY_SOURCE")
    seeded = store.ensure_seed_policy(payload, note="initial_seed")
    return _to_snapshot(seeded, store.backend_mode)


def get_active_policy_snapshot(store: MangroveVaultStore) -> PolicySnapshot:
    """Fetch the currently active policy snapshot or raise if unseeded."""
    rec = store.get_active_policy()
    if rec is None:
        raise RuntimeError("POLICY_VAULT_UNSEEDED")
    return _to_snapshot(rec, store.backend_mode)


def publish_policy_update(
    store: MangroveVaultStore,
    new_payload: dict[str, Any],
    expected_version: int,
    note: str = "policy_update",
) -> PolicyPublishResult:
    """Publish a validated policy update under SQLite BEGIN IMMEDIATE optimistic locking."""
    clean_payload = validate_policy_payload(new_payload)
    previous = store.get_active_policy()
    prev_hash = str(previous["config_hash"]) if previous else None
    try:
        committed = store.publish_policy(clean_payload, expected_version=expected_version, note=note)
    except StalePolicyVersionError:
        raise
    snapshot = _to_snapshot(committed, store.backend_mode)
    invalidation = InvalidationBroadcast(
        previous_config_hash=prev_hash,
        new_config_hash=snapshot.config_hash,
        policy_version=snapshot.version,
        invalidated_modules=DOWNSTREAM_CACHE_TARGETS,
        reason="policy_publish",
    )
    return PolicyPublishResult(snapshot=snapshot, invalidation=invalidation)


def rollback_policy_version(
    store: MangroveVaultStore,
    target_version: int,
    expected_version: int,
    note: str | None = None,
) -> PolicyRollbackResult:
    """Rollback policy content to target_version by publishing a new monotonic version."""
    target = store.get_policy_version(target_version)
    if target is None:
        raise ValueError(f"TARGET_POLICY_VERSION_NOT_FOUND:{target_version}")
    previous = store.get_active_policy()
    prev_hash = str(previous["config_hash"]) if previous else None
    restored_payload = validate_policy_payload(target["payload"])
    rollback_note = note or f"rollback_to_v{target_version}"
    committed = store.publish_policy(
        restored_payload,
        expected_version=expected_version,
        note=rollback_note,
    )
    snapshot = _to_snapshot(committed, store.backend_mode)
    invalidation = InvalidationBroadcast(
        previous_config_hash=prev_hash,
        new_config_hash=snapshot.config_hash,
        policy_version=snapshot.version,
        invalidated_modules=DOWNSTREAM_CACHE_TARGETS,
        reason=f"rollback_to_v{target_version}",
    )
    return PolicyRollbackResult(
        restored_from_version=target_version,
        snapshot=snapshot,
        invalidation=invalidation,
    )
