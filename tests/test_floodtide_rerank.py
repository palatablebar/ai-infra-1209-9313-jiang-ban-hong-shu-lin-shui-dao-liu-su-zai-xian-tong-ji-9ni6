"""Independent unit tests for floodtide_rerank."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from mangrove_sup_rank.floodtide_rerank import (
    FloodtideRerankCache,
    check_adjacent_windows_disjoint,
    half_open_contains,
    half_open_overlaps,
    parse_hazard_windows,
    rerank_for_floodtide,
)
from mangrove_sup_rank.flowband_div_mixer.contracts import (
    DiversifiedCreekItem,
    DiversityMixResult,
    QuotaAllocation,
)


def _epoch(iso_ts: str) -> float:
    return datetime.fromisoformat(iso_ts.replace("Z", "+00:00")).timestamp()


def _div_item(pos: int, cid: str, band: str, score: float, tel_iso: str) -> DiversifiedCreekItem:
    return DiversifiedCreekItem(
        position=pos,
        creek_id=cid,
        creek_name=cid,
        flow_band=band,
        canopy_type="rhizophora_arch",
        safety_score=score,
        calibrated_prob=0.8,
        diversity_penalty=0.0,
        diversified_score=score,
        telemetry_epoch_s=_epoch(tel_iso),
        exposure_rank=pos,
    )


def _mix_result(items: tuple[DiversifiedCreekItem, ...]) -> DiversityMixResult:
    plan = QuotaAllocation(len(items), {"slack": 0.5, "moderate": 0.5}, {"slack": 1, "moderate": 1}, 2, True)
    return DiversityMixResult(
        request_id="REQ-FT-1",
        config_hash="hash-ft-1",
        quota_plan=plan,
        slated=items,
        overflow=(),
        max_flow_band_streak=1,
        max_canopy_streak=1,
        band_distribution={"slack": 1, "moderate": 1},
    )


class TestFloodtideRerank(unittest.TestCase):
    def test_half_open_window_boundary_exclusion(self) -> None:
        # Window [06:00, 07:30) for CRK-END-SAFE; [07:30, 09:00) for CRK-START-HIT
        dep = _epoch("2026-12-07T07:30:00Z")
        end = _epoch("2026-12-07T08:15:00Z")
        items = (
            _div_item(1, "CRK-END-SAFE", "moderate", 4.0, "2026-12-07T07:20:00Z"),
            _div_item(2, "CRK-START-HIT", "slack", 4.5, "2026-12-07T07:25:00Z"),
        )
        policy = {
            "slate_size": 4,
            "floodtide_rerank": {"freshness_half_life_minutes": 90.0, "max_telemetry_age_minutes": 360.0},
            "hazard_windows": [
                {
                    "window_id": "HW-1",
                    "creek_id": "CRK-END-SAFE",
                    "start_utc": "2026-12-07T06:00:00Z",
                    "end_utc": "2026-12-07T07:30:00Z",
                },
                {
                    "window_id": "HW-2",
                    "creek_id": "CRK-START-HIT",
                    "start_utc": "2026-12-07T07:30:00Z",
                    "end_utc": "2026-12-07T09:00:00Z",
                },
            ],
        }
        res = rerank_for_floodtide(_mix_result(items), policy, dep, end, config_hash="hash-ft-1")
        self.assertEqual([i.creek_id for i in res.final_slate], ["CRK-END-SAFE"])
        self.assertEqual([e.creek_id for e in res.excluded], ["CRK-START-HIT"])
        self.assertEqual(res.excluded[0].reason_code, "FLOOD_SURGE_ACTIVE")

    def test_adjacent_half_open_windows_do_not_collide(self) -> None:
        wins = parse_hazard_windows(
            [
                {
                    "window_id": "W-AM",
                    "creek_id": "CRK-A",
                    "start_utc": "2026-12-07T06:00:00Z",
                    "end_utc": "2026-12-07T07:30:00Z",
                },
                {
                    "window_id": "W-MID",
                    "creek_id": "CRK-A",
                    "start_utc": "2026-12-07T07:30:00Z",
                    "end_utc": "2026-12-07T09:00:00Z",
                },
            ]
        )
        ok, collisions = check_adjacent_windows_disjoint(wins)
        self.assertTrue(ok)
        self.assertEqual(collisions, [])
        t_boundary = _epoch("2026-12-07T07:30:00Z")
        self.assertFalse(half_open_contains(t_boundary, wins[0].start_epoch_s, wins[0].end_epoch_s))
        self.assertTrue(half_open_contains(t_boundary, wins[1].start_epoch_s, wins[1].end_epoch_s))
        self.assertFalse(half_open_overlaps(wins[0].start_epoch_s, wins[0].end_epoch_s, wins[1].start_epoch_s, wins[1].end_epoch_s))

    def test_stale_telemetry_excluded_and_freshness_decay_orders(self) -> None:
        dep = _epoch("2026-12-07T08:00:00Z")
        end = _epoch("2026-12-07T09:00:00Z")
        items = (
            _div_item(1, "CRK-STALE", "slack", 4.5, "2026-12-07T00:00:00Z"),
            _div_item(2, "CRK-AGING", "moderate", 3.2, "2026-12-07T05:00:00Z"),
            _div_item(3, "CRK-FRESH", "brisk", 3.2, "2026-12-07T07:55:00Z"),
        )
        policy = {
            "slate_size": 4,
            "floodtide_rerank": {"freshness_half_life_minutes": 60.0, "max_telemetry_age_minutes": 240.0},
            "hazard_windows": [],
        }
        res = rerank_for_floodtide(_mix_result(items), policy, dep, end, config_hash="hash-ft-1")
        self.assertEqual([e.creek_id for e in res.excluded], ["CRK-STALE"])
        self.assertEqual(res.excluded[0].reason_code, "STALE_BUOY_TELEMETRY")
        self.assertEqual(res.final_slate[0].creek_id, "CRK-FRESH")
        self.assertGreater(res.final_slate[0].freshness_decay, res.final_slate[1].freshness_decay)

    def test_rerank_cache_invalidation_on_config_hash_change(self) -> None:
        dep = _epoch("2026-12-07T08:00:00Z")
        end = _epoch("2026-12-07T09:00:00Z")
        mix = _mix_result((_div_item(1, "CRK-1", "slack", 3.0, "2026-12-07T07:50:00Z"),))
        policy = {"slate_size": 4, "floodtide_rerank": {}, "hazard_windows": []}
        cache = FloodtideRerankCache()

        r1 = rerank_for_floodtide(mix, policy, dep, end, config_hash="h1", cache=cache)
        r2 = rerank_for_floodtide(mix, policy, dep, end, config_hash="h1", cache=cache)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        evicted = cache.invalidate_except("h2")
        self.assertEqual(evicted, 1)
        r3 = rerank_for_floodtide(mix, policy, dep, end, config_hash="h2", cache=cache)
        self.assertFalse(r3.cache_hit)

    def test_invalid_inverted_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_hazard_windows(
                [
                    {
                        "window_id": "W-BAD",
                        "creek_id": "CRK-X",
                        "start_utc": "2026-12-07T09:00:00Z",
                        "end_utc": "2026-12-07T09:00:00Z",
                    }
                ]
            )

    def test_reinterleaves_to_avoid_band_streak_after_hazard_removal(self) -> None:
        dep = _epoch("2026-12-07T08:00:00Z")
        end = _epoch("2026-12-07T09:00:00Z")
        items = (
            _div_item(1, "CRK-M1", "moderate", 4.0, "2026-12-07T07:55:00Z"),
            _div_item(2, "CRK-HAZ", "slack", 3.9, "2026-12-07T07:55:00Z"),
            _div_item(3, "CRK-M2", "moderate", 3.8, "2026-12-07T07:55:00Z"),
            _div_item(4, "CRK-B1", "brisk", 3.5, "2026-12-07T07:55:00Z"),
        )
        policy = {
            "slate_size": 4,
            "floodtide_rerank": {},
            "hazard_windows": [
                {
                    "window_id": "W-HAZ",
                    "creek_id": "CRK-HAZ",
                    "start_utc": "2026-12-07T08:00:00Z",
                    "end_utc": "2026-12-07T09:00:00Z",
                }
            ],
        }
        res = rerank_for_floodtide(_mix_result(items), policy, dep, end, config_hash="h1")
        self.assertEqual(res.max_flow_band_streak, 1)


if __name__ == "__main__":
    unittest.main()
