"""Independent unit tests for mangrove_policy_vault."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mangrove_sup_rank.mangrove_db import MangroveVaultStore, StalePolicyVersionError
from mangrove_sup_rank.mangrove_policy_vault import (
    DOWNSTREAM_CACHE_TARGETS,
    ensure_vault_seeded,
    get_active_policy_snapshot,
    publish_policy_update,
    rollback_policy_version,
    validate_policy_payload,
)


def _sample_policy(slate_size: int = 6) -> dict:
    return {
        "policy_id": "mangrove-sup-rank-default",
        "slate_size": slate_size,
        "flow_band_quotas": {"slack": 0.25, "moderate": 0.40, "brisk": 0.25, "swift": 0.10},
        "calibration": {"temperature": 1.65, "ood_energy_threshold": 6.5},
        "hazard_windows": [
            {
                "window_id": "HW-1",
                "creek_id": "CRK-1",
                "start_utc": "2026-12-07T06:00:00Z",
                "end_utc": "2026-12-07T07:30:00Z",
            }
        ],
    }


class TestMangrovePolicyVault(unittest.TestCase):
    def test_seed_and_publish_monotonic_version_and_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MangroveVaultStore(Path(tmp) / "vault.sqlite")
            v1 = ensure_vault_seeded(store, fallback_payload=_sample_policy(6))
            self.assertEqual(v1.version, 1)

            pub = publish_policy_update(store, _sample_policy(8), expected_version=1, note="expand_slate")
            self.assertEqual(pub.snapshot.version, 2)
            self.assertNotEqual(pub.snapshot.config_hash, v1.config_hash)
            self.assertEqual(pub.invalidation.invalidated_modules, DOWNSTREAM_CACHE_TARGETS)
            self.assertEqual(pub.invalidation.previous_config_hash, v1.config_hash)

    def test_stale_version_optimistic_lock_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MangroveVaultStore(Path(tmp) / "vault.sqlite")
            ensure_vault_seeded(store, fallback_payload=_sample_policy(6))
            publish_policy_update(store, _sample_policy(7), expected_version=1, note="v2")

            with self.assertRaises(StalePolicyVersionError) as ctx:
                publish_policy_update(store, _sample_policy(9), expected_version=1, note="stale_overwrite")
            self.assertEqual(ctx.exception.expected_version, 1)
            self.assertEqual(ctx.exception.actual_version, 2)
            self.assertEqual(get_active_policy_snapshot(store).payload["slate_size"], 7)

    def test_rollback_creates_new_monotonic_version_and_broadcasts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MangroveVaultStore(Path(tmp) / "vault.sqlite")
            v1 = ensure_vault_seeded(store, fallback_payload=_sample_policy(6))
            publish_policy_update(store, _sample_policy(9), expected_version=1, note="v2")

            rb = rollback_policy_version(store, target_version=1, expected_version=2)
            self.assertEqual(rb.restored_from_version, 1)
            self.assertEqual(rb.snapshot.version, 3)
            self.assertEqual(rb.snapshot.payload["slate_size"], v1.payload["slate_size"])
            self.assertEqual(len(rb.invalidation.invalidated_modules), 3)

    def test_validation_rejects_invalid_quota_and_window(self) -> None:
        bad_quota = _sample_policy(6)
        bad_quota["flow_band_quotas"] = {"slack": 0.0, "moderate": 0.0}
        with self.assertRaises(ValueError):
            validate_policy_payload(bad_quota)

        bad_win = _sample_policy(6)
        bad_win["hazard_windows"][0]["end_utc"] = "2026-12-07T05:00:00Z"
        with self.assertRaises(ValueError):
            validate_policy_payload(bad_win)

    def test_rollback_missing_target_version_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MangroveVaultStore(Path(tmp) / "vault.sqlite")
            ensure_vault_seeded(store, fallback_payload=_sample_policy(6))
            with self.assertRaises(ValueError):
                rollback_policy_version(store, target_version=99, expected_version=1)

    def test_unseeded_store_raises_runtime_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MangroveVaultStore(Path(tmp) / "empty.sqlite")
            with self.assertRaises(RuntimeError):
                get_active_policy_snapshot(store)


if __name__ == "__main__":
    unittest.main()
