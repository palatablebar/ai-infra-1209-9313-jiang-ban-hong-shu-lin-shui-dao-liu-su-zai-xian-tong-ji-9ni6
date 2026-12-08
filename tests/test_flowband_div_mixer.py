"""Independent unit tests for flowband_div_mixer."""

from __future__ import annotations

import unittest

from mangrove_sup_rank.channel_safety_ranker.contracts import RankedCreekScore, SafetyRankResult
from mangrove_sup_rank.flowband_div_mixer import (
    allocate_largest_remainder_quotas,
    diversify_creek_slate,
    max_consecutive_streak,
)


def _ranked_item(cid: str, band: str, canopy: str, score: float) -> RankedCreekScore:
    return RankedCreekScore(
        creek_id=cid,
        creek_name=cid,
        flow_band=band,
        canopy_type=canopy,
        raw_logit=score,
        safety_score=score,
        calibrated_prob=0.75,
        slate_attention_weight=0.1,
        helmholtz_energy=-1.2,
        z_l2_norm=1.1,
        ood_rejected=False,
        ood_reason=None,
        preferred_canopy_hit=True,
        telemetry_epoch_s=1765090000.0,
        exposure_rank=1,
    )


class TestFlowbandDivMixer(unittest.TestCase):
    def test_largest_remainder_quota_conservation(self) -> None:
        shares = {"slack": 0.25, "moderate": 0.40, "brisk": 0.25, "swift": 0.10}
        for slate_size in (1, 3, 5, 6, 7, 10, 13):
            plan = allocate_largest_remainder_quotas(slate_size, shares)
            self.assertTrue(plan.conservation_verified)
            self.assertEqual(plan.total_allocated, slate_size)
            self.assertEqual(sum(plan.allocated_counts.values()), slate_size)

    def test_naive_rounding_breaks_where_hamilton_conserves(self) -> None:
        # With slate_size=7 and shares={0.25, 0.40, 0.25, 0.10}, naive int(round(7*p)) sums to 2+3+2+1=8 != 7
        shares = {"slack": 0.25, "moderate": 0.40, "brisk": 0.25, "swift": 0.10}
        naive_sum = sum(round(7 * p) for p in shares.values())
        self.assertEqual(naive_sum, 8)
        plan = allocate_largest_remainder_quotas(7, shares)
        self.assertEqual(sum(plan.allocated_counts.values()), 7)

    def test_sliding_window_prevents_consecutive_flowband_streaks(self) -> None:
        items = (
            _ranked_item("C1", "moderate", "rhizophora_arch", 5.0),
            _ranked_item("C2", "moderate", "avicennia_open", 4.9),
            _ranked_item("C3", "moderate", "kandelia_tunnel", 4.8),
            _ranked_item("C4", "slack", "bruguiera_lagoon", 4.2),
            _ranked_item("C5", "brisk", "rhizophora_arch", 4.1),
            _ranked_item("C6", "swift", "avicennia_open", 3.9),
        )
        sr = SafetyRankResult("REQ-DIV-1", "hash-1", False, 1.5, items, (), 0)
        policy = {
            "slate_size": 6,
            "flow_band_quotas": {"slack": 0.25, "moderate": 0.40, "brisk": 0.25, "swift": 0.10},
            "diversity_limits": {"max_consecutive_flow_band": 1, "max_consecutive_canopy": 1, "scatter_window": 3},
        }
        mixed = diversify_creek_slate(sr, policy)
        self.assertEqual(len(mixed.slated), 6)
        self.assertEqual(mixed.max_flow_band_streak, 1)

    def test_capacity_rebalancing_when_fewer_candidates_than_slate(self) -> None:
        items = (
            _ranked_item("C1", "slack", "rhizophora_arch", 3.5),
            _ranked_item("C2", "moderate", "avicennia_open", 3.2),
            _ranked_item("C3", "brisk", "kandelia_tunnel", 2.9),
        )
        sr = SafetyRankResult("REQ-DIV-2", "hash-1", False, 1.5, items, (), 0)
        policy = {
            "slate_size": 6,
            "flow_band_quotas": {"slack": 0.25, "moderate": 0.40, "brisk": 0.25, "swift": 0.10},
            "diversity_limits": {"max_consecutive_flow_band": 1, "max_consecutive_canopy": 2, "scatter_window": 3},
        }
        mixed = diversify_creek_slate(sr, policy)
        self.assertEqual(len(mixed.slated), 3)
        self.assertEqual(mixed.quota_plan.total_allocated, 6)

    def test_overflow_retains_unslated_candidates(self) -> None:
        items = tuple(_ranked_item(f"C{i}", ["slack", "moderate", "brisk", "swift"][i % 4], "rhizophora_arch", 5.0 - 0.2 * i) for i in range(8))
        sr = SafetyRankResult("REQ-DIV-3", "hash-1", False, 1.5, items, (), 0)
        policy = {
            "slate_size": 4,
            "flow_band_quotas": {"slack": 0.25, "moderate": 0.25, "brisk": 0.25, "swift": 0.25},
        }
        mixed = diversify_creek_slate(sr, policy)
        self.assertEqual(len(mixed.slated), 4)
        self.assertEqual(len(mixed.overflow), 4)

    def test_max_consecutive_streak_helper(self) -> None:
        self.assertEqual(max_consecutive_streak([]), 0)
        self.assertEqual(max_consecutive_streak(["a", "b", "a"]), 1)
        self.assertEqual(max_consecutive_streak(["a", "a", "b", "b", "b", "a"]), 3)


if __name__ == "__main__":
    unittest.main()
