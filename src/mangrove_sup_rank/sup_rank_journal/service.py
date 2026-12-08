"""Hash-chained ranking journal persistence, tamper audit, and atomic JSON export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from mangrove_sup_rank.floodtide_rerank.contracts import FloodtideRerankResult
from mangrove_sup_rank.mangrove_db import MangroveVaultStore, atomic_write_json, utc_now_iso
from mangrove_sup_rank.mangrove_policy_vault.contracts import PolicySnapshot

from .contracts import (
    GENESIS_HASH,
    ChainVerificationReport,
    JournalEntry,
    JournalExportReceipt,
)


def compute_entry_hash(
    entry_id: str,
    request_id: str,
    policy_version: int,
    config_hash: str,
    prev_hash: str,
    created_utc: str,
    payload: dict[str, Any],
) -> str:
    """Compute canonical SHA-256 digest binding chain link and decision payload."""
    body = {
        "entry_id": entry_id,
        "request_id": request_id,
        "policy_version": int(policy_version),
        "config_hash": config_hash,
        "prev_hash": prev_hash,
        "created_utc": created_utc,
        "payload": payload,
    }
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class JournalExportCache:
    """Cache for exported journal snapshots invalidated on config_hash or head_hash change."""

    def __init__(self) -> None:
        self._last_signature: str | None = None
        self._last_receipt: JournalExportReceipt | None = None

    def get_if_fresh(self, config_hash: str, head_hash: str, export_path: str) -> JournalExportReceipt | None:
        sig = f"{config_hash}:{head_hash}:{export_path}"
        if self._last_signature == sig and self._last_receipt is not None and Path(export_path).is_file():
            return JournalExportReceipt(
                export_path=self._last_receipt.export_path,
                config_hash=self._last_receipt.config_hash,
                cache_hit=True,
                entry_count=self._last_receipt.entry_count,
                chain_valid=self._last_receipt.chain_valid,
                bundle_sha256=self._last_receipt.bundle_sha256,
            )
        return None

    def store(self, config_hash: str, head_hash: str, receipt: JournalExportReceipt) -> None:
        self._last_signature = f"{config_hash}:{head_hash}:{receipt.export_path}"
        self._last_receipt = receipt

    def invalidate_on_config(self, active_config_hash: str) -> bool:
        if self._last_receipt is not None and self._last_receipt.config_hash != active_config_hash:
            self._last_signature = None
            self._last_receipt = None
            return True
        return False


def record_ranking_decision(
    store: MangroveVaultStore,
    rerank_result: FloodtideRerankResult,
    policy_snapshot: PolicySnapshot,
    ood_rejected_ids: Sequence[str] = (),
    quarantined_ids: Sequence[str] = (),
    local_trust_evidence: Sequence[dict[str, Any]] = (),
) -> JournalEntry:
    """Append a hash-chained ranking decision entry to the vault journal."""
    existing = store.list_journal_entries()
    prev_hash = str(existing[-1]["entry_hash"]) if existing else GENESIS_HASH
    seq_hint = len(existing) + 1
    created_utc = utc_now_iso()
    entry_id = f"JRN-{seq_hint:05d}-{rerank_result.config_hash[:8]}"

    payload = {
        "final_creek_ids": [item.creek_id for item in rerank_result.final_slate],
        "final_flow_bands": [item.flow_band for item in rerank_result.final_slate],
        "excluded_hazard_ids": [item.creek_id for item in rerank_result.excluded],
        "ood_rejected_ids": list(ood_rejected_ids),
        "quarantined_ids": list(quarantined_ids),
        "max_flow_band_streak": rerank_result.max_flow_band_streak,
        "departure_utc": rerank_result.departure_utc,
        # Audit basis for local-vs-global prior adoption; bound into the hash chain so any
        # tampering with the trust rationale breaks chain verification.
        "local_trust_evidence": [dict(item) for item in local_trust_evidence],
    }
    entry_hash = compute_entry_hash(
        entry_id=entry_id,
        request_id=rerank_result.request_id,
        policy_version=policy_snapshot.version,
        config_hash=policy_snapshot.config_hash,
        prev_hash=prev_hash,
        created_utc=created_utc,
        payload=payload,
    )
    stored = store.append_journal_entry(
        {
            "entry_id": entry_id,
            "request_id": rerank_result.request_id,
            "policy_version": policy_snapshot.version,
            "config_hash": policy_snapshot.config_hash,
            "prev_hash": prev_hash,
            "entry_hash": entry_hash,
            "created_utc": created_utc,
            "payload": payload,
        }
    )
    return JournalEntry(
        seq=int(stored["seq"]),
        entry_id=stored["entry_id"],
        request_id=stored["request_id"],
        policy_version=int(stored["policy_version"]),
        config_hash=stored["config_hash"],
        prev_hash=stored["prev_hash"],
        entry_hash=stored["entry_hash"],
        created_utc=stored["created_utc"],
        payload=stored["payload"],
    )


def verify_journal_chain(entries: Sequence[dict[str, Any] | JournalEntry]) -> ChainVerificationReport:
    """Verify hash-chain continuity and per-entry SHA-256 integrity across all entries."""
    tampered: list[int] = []
    reasons: list[str] = []
    expected_prev = GENESIS_HASH

    for idx, raw in enumerate(entries):
        rec = raw.to_dict() if isinstance(raw, JournalEntry) else dict(raw)
        if str(rec.get("prev_hash", "")) != expected_prev:
            tampered.append(idx)
            reasons.append(f"INDEX_{idx}_PREV_HASH_MISMATCH")
        recomputed = compute_entry_hash(
            entry_id=str(rec.get("entry_id", "")),
            request_id=str(rec.get("request_id", "")),
            policy_version=int(rec.get("policy_version", 0)),
            config_hash=str(rec.get("config_hash", "")),
            prev_hash=str(rec.get("prev_hash", "")),
            created_utc=str(rec.get("created_utc", "")),
            payload=dict(rec.get("payload") or {}),
        )
        recorded_hash = str(rec.get("entry_hash", ""))
        if recomputed != recorded_hash:
            if idx not in tampered:
                tampered.append(idx)
            reasons.append(f"INDEX_{idx}_DIGEST_MISMATCH")
        expected_prev = recorded_hash

    head_hash = expected_prev if entries else GENESIS_HASH
    return ChainVerificationReport(
        valid=(len(tampered) == 0),
        total_entries=len(entries),
        tampered_indices=tuple(tampered),
        failure_reasons=tuple(reasons),
        head_hash=head_hash,
    )


def export_journal_bundle(
    store: MangroveVaultStore,
    export_path: str | Path,
    active_config_hash: str,
    cache: JournalExportCache | None = None,
) -> JournalExportReceipt:
    """Verify and atomically write the full ranking journal bundle to JSON."""
    entries = store.list_journal_entries()
    verification = verify_journal_chain(entries)
    resolved_path = str(Path(export_path))

    if cache is not None:
        cached = cache.get_if_fresh(active_config_hash, verification.head_hash, resolved_path)
        if cached is not None:
            return cached

    bundle = {
        "schema_version": "1.0",
        "active_config_hash": active_config_hash,
        "verification": verification.to_dict(),
        "entries": entries,
    }
    atomic_write_json(Path(resolved_path), bundle)
    bundle_bytes = json.dumps(bundle, sort_keys=True, ensure_ascii=False).encode("utf-8")
    bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()

    receipt = JournalExportReceipt(
        export_path=resolved_path,
        config_hash=active_config_hash,
        cache_hit=False,
        entry_count=len(entries),
        chain_valid=verification.valid,
        bundle_sha256=bundle_sha,
    )
    if cache is not None:
        cache.store(active_config_hash, verification.head_hash, receipt)
    return receipt
