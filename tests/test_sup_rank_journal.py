"""Independent unit tests for sup_rank_journal."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mangrove_sup_rank.floodtide_rerank.contracts import FinalCreekSlateItem, FloodtideRerankResult
from mangrove_sup_rank.mangrove_db import MangroveVaultStore
from mangrove_sup_rank.mangrove_policy_vault.contracts import PolicySnapshot
from mangrove_sup_rank.sup_rank_journal import (
    GENESIS_HASH,
    JournalExportCache,
    export_journal_bundle,
    record_ranking_decision,
    verify_journal_chain,
)


def _dummy_rerank(req_id: str, config_hash: str) -> FloodtideRerankResult:
    item = FinalCreekSlateItem(
        final_rank=1,
        creek_id="CRK-DONGZHAI-01",
        creek_name="东寨港西支",
        flow_band="slack",
        canopy_type="rhizophora_arch",
        diversified_score=3.1,
        freshness_decay=0.9,
        final_rerank_score=3.4,
        telemetry_age_minutes=12.0,
        calibrated_prob=0.82,
        exposure_rank=1,
    )
    return FloodtideRerankResult(
        request_id=req_id,
        config_hash=config_hash,
        cache_hit=False,
        departure_utc="2026-12-07T07:30:00Z",
        trip_end_utc="2026-12-07T08:30:00Z",
        final_slate=(item,),
        excluded=(),
        max_flow_band_streak=1,
    )


def _dummy_policy(ver: int, cfg_hash: str) -> PolicySnapshot:
    return PolicySnapshot(
        version=ver,
        policy_id="mangrove-sup-rank-default",
        config_hash=cfg_hash,
        payload={"version": ver},
        note="test",
        created_utc="2026-12-07T07:00:00Z",
        backend_mode="sqlite_wal",
    )


class TestSupRankJournal(unittest.TestCase):
    def test_hash_chain_links_and_verifies_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MangroveVaultStore(Path(tmp) / "journal.sqlite")
            e1 = record_ranking_decision(store, _dummy_rerank("REQ-1", "h1"), _dummy_policy(1, "h1"))
            e2 = record_ranking_decision(store, _dummy_rerank("REQ-2", "h1"), _dummy_policy(1, "h1"))

            self.assertEqual(e1.prev_hash, GENESIS_HASH)
            self.assertEqual(e2.prev_hash, e1.entry_hash)
            rep = verify_journal_chain(store.list_journal_entries())
            self.assertTrue(rep.valid)
            self.assertEqual(rep.total_entries, 2)
            self.assertEqual(rep.head_hash, e2.entry_hash)

    def test_tamper_detection_catches_modified_payload_and_broken_link(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MangroveVaultStore(Path(tmp) / "journal.sqlite")
            record_ranking_decision(store, _dummy_rerank("REQ-1", "h1"), _dummy_policy(1, "h1"))
            record_ranking_decision(store, _dummy_rerank("REQ-2", "h1"), _dummy_policy(1, "h1"))

            entries = store.list_journal_entries()
            entries[0]["payload"]["final_creek_ids"] = ["CRK-FORGED"]
            rep = verify_journal_chain(entries)
            self.assertFalse(rep.valid)
            self.assertIn(0, rep.tampered_indices)
            self.assertIn("INDEX_0_DIGEST_MISMATCH", rep.failure_reasons)

    def test_atomic_json_export_writes_valid_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MangroveVaultStore(Path(tmp) / "journal.sqlite")
            record_ranking_decision(store, _dummy_rerank("REQ-1", "h1"), _dummy_policy(1, "h1"))
            export_path = Path(tmp) / "exports" / "bundle.json"

            receipt = export_journal_bundle(store, export_path, active_config_hash="h1")
            self.assertTrue(export_path.is_file())
            self.assertTrue(receipt.chain_valid)
            self.assertEqual(receipt.entry_count, 1)

            loaded = json.loads(export_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["active_config_hash"], "h1")
            self.assertTrue(loaded["verification"]["valid"])

    def test_export_cache_invalidated_when_config_hash_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MangroveVaultStore(Path(tmp) / "journal.sqlite")
            record_ranking_decision(store, _dummy_rerank("REQ-1", "h1"), _dummy_policy(1, "h1"))
            export_path = Path(tmp) / "bundle.json"
            cache = JournalExportCache()

            r1 = export_journal_bundle(store, export_path, active_config_hash="h1", cache=cache)
            r2 = export_journal_bundle(store, export_path, active_config_hash="h1", cache=cache)
            self.assertFalse(r1.cache_hit)
            self.assertTrue(r2.cache_hit)

            self.assertTrue(cache.invalidate_on_config("h2"))
            r3 = export_journal_bundle(store, export_path, active_config_hash="h2", cache=cache)
            self.assertFalse(r3.cache_hit)
            self.assertEqual(r3.config_hash, "h2")

    def test_empty_journal_chain_is_valid_with_genesis_head(self) -> None:
        rep = verify_journal_chain([])
        self.assertTrue(rep.valid)
        self.assertEqual(rep.total_entries, 0)
        self.assertEqual(rep.head_hash, GENESIS_HASH)

    def test_broken_prev_hash_on_second_entry_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MangroveVaultStore(Path(tmp) / "journal.sqlite")
            record_ranking_decision(store, _dummy_rerank("REQ-1", "h1"), _dummy_policy(1, "h1"))
            record_ranking_decision(store, _dummy_rerank("REQ-2", "h1"), _dummy_policy(1, "h1"))
            entries = store.list_journal_entries()
            entries[1]["prev_hash"] = "f" * 64
            rep = verify_journal_chain(entries)
            self.assertFalse(rep.valid)
            self.assertIn("INDEX_1_PREV_HASH_MISMATCH", rep.failure_reasons)


if __name__ == "__main__":
    unittest.main()
