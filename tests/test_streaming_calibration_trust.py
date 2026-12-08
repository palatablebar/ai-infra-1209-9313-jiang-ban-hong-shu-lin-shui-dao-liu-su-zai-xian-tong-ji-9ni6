"""Unit tests for fused streaming calibration, shard merge, and local-prior trust gate."""

from __future__ import annotations

import math
import random
import time
import unittest

from mangrove_sup_rank.current_welford_norm import (
    FusedStreamingWelford,
    TRUST_FULL,
    TRUST_GATED,
    TRUST_SHRINK,
    WelfordAccumulatorState,
    build_local_trust_decision,
    calibrate_candidates_streaming,
    calibrate_readings_streaming,
    calibrate_region_priors,
    calibrate_sharded,
    priors_from_seed_dict,
)
from mangrove_sup_rank.current_welford_norm.service import fit_welford_priors
from mangrove_sup_rank.paddler_ctx_prep.contracts import CreekCandidate

SEED_PRIORS = {
    "flow_velocity_kts": {"count": 48, "mean": 1.45, "m2": 26.88, "eps": 1e-8},
    "salinity_psu": {"count": 48, "mean": 23.8, "m2": 720.0, "eps": 1e-8},
    "depth_m": {"count": 48, "mean": 1.65, "m2": 18.4, "eps": 1e-8},
    "wind_shear_kts": {"count": 48, "mean": 1.15, "m2": 14.2, "eps": 1e-8},
}


def _creek(cid: str, region: str, flow: float, width: float = 10.0, sal: float = 24.0) -> CreekCandidate:
    return CreekCandidate(
        creek_id=cid,
        creek_name=cid,
        flow_velocity_kts=flow,
        salinity_psu=sal,
        depth_m=1.6,
        wind_shear_kts=0.7,
        canopy_type="rhizophora_arch",
        channel_width_m=width,
        min_board_ft=9.5,
        max_board_ft=13.0,
        skill_floor="beginner",
        base_relevance_logit=2.0,
        telemetry_updated_utc="2026-12-07T07:10:00Z",
        telemetry_epoch_s=0.0,
        exposure_rank=1,
        board_fit_bonus=0.5,
        skill_headroom=1,
        is_pad=False,
        flow_velocity_raw=flow,
        flow_velocity_unit="kts",
        region_id=region,
    )


class TestStreamingCalibration(unittest.TestCase):
    def setUp(self) -> None:
        random.seed(11)
        self.n = 100_000
        self.rows = [
            [
                random.gauss(1.45, 0.8),
                random.gauss(24.0, 3.0),
                random.gauss(1.6, 0.3),
                random.gauss(1.1, 0.4),
            ]
            for _ in range(self.n)
        ]

    def test_sharded_merge_matches_whole_batch(self) -> None:
        whole = calibrate_readings_streaming(self.rows)
        shards = [
            self.rows[:25000],
            self.rows[25000:50000],
            self.rows[50000:75000],
            self.rows[75000:],
        ]
        sharded = calibrate_sharded(shards)
        self.assertEqual(whole.total_readings, sharded.total_readings, self.n)
        for feature, state in whole.feature_states.items():
            other = sharded.feature_states[feature]
            self.assertEqual(state.count, other.count)
            self.assertLessEqual(abs(state.mean - other.mean), 1e-10 * max(1.0, abs(state.mean)))
            self.assertLessEqual(abs(state.m2 - other.m2), 1e-12 * max(1.0, abs(state.m2)))

    def test_associative_accumulator_merge(self) -> None:
        a = FusedStreamingWelford()
        a.update_many(self.rows[:30000])
        b = FusedStreamingWelford()
        b.update_many(self.rows[30000:70000])
        c = FusedStreamingWelford()
        c.update_many(self.rows[70000:])
        merged = a.merge(b).merge(c)
        whole = calibrate_readings_streaming(self.rows).feature_states
        for feature, state in whole.items():
            self.assertEqual(merged.to_states()[feature].count, state.count)
            self.assertLessEqual(
                abs(merged.to_states()[feature].mean - state.mean), 1e-10 * max(1.0, abs(state.mean))
            )

    def test_extra_state_memory_is_size_independent(self) -> None:
        small = calibrate_readings_streaming(self.rows[:10_000])
        large = calibrate_readings_streaming(self.rows)
        # Reported peak state footprint is a fixed accumulator budget, not per-reading storage.
        self.assertEqual(small.peak_extra_state_bytes, large.peak_extra_state_bytes)
        self.assertLess(large.peak_extra_state_bytes, 1024)

    def test_streaming_matches_legacy_fit_statistics(self) -> None:
        creeks = [_creek(f"CRK-{i}", "R", self.rows[i][0], sal=self.rows[i][1]) for i in range(20_000)]
        legacy = fit_welford_priors(creeks)
        streamed = calibrate_candidates_streaming(creeks).feature_states
        for feature in legacy:
            self.assertEqual(legacy[feature].count, streamed[feature].count)
            self.assertAlmostEqual(legacy[feature].mean, streamed[feature].mean, places=10)
            self.assertAlmostEqual(legacy[feature].m2, streamed[feature].m2, places=6)

    def test_fused_calibration_is_at_least_30pct_faster(self) -> None:
        creeks = [_creek(f"CRK-{i}", "R", self.rows[i][0], sal=self.rows[i][1]) for i in range(self.n)]
        start = time.perf_counter()
        for _ in range(3):
            fit_welford_priors(creeks)
        legacy_elapsed = (time.perf_counter() - start) / 3
        start = time.perf_counter()
        for _ in range(3):
            calibrate_candidates_streaming(creeks)
        streamed_elapsed = (time.perf_counter() - start) / 3
        self.assertLess(streamed_elapsed, 0.7 * legacy_elapsed)


class TestLocalTrustGate(unittest.TestCase):
    def setUp(self) -> None:
        self.global_states = priors_from_seed_dict(SEED_PRIORS)

    def test_thin_narrow_creek_is_gated_and_keeps_baseline(self) -> None:
        narrow = [_creek(f"CRK-N-{i}", "NARROW", 3.6, width=3.2) for i in range(3)]
        reports = calibrate_region_priors(narrow, self.global_states)
        report = reports["NARROW"]
        self.assertTrue(report.narrow_creek)
        flow = next(d for d in report.trust_decisions if d.feature_name == "flow_velocity_kts")
        self.assertEqual(flow.trust_mode, TRUST_GATED)
        self.assertEqual(flow.local_weight, 0.0)
        self.assertEqual(flow.blended_mean, self.global_states["flow_velocity_kts"].mean)
        self.assertTrue(flow.swift_signal_detected)
        self.assertIn("SWIFT_SIGNAL_HELD_PENDING_SAMPLE_SUFFICIENCY", flow.reasons)
        self.assertIn("NARROW_CREEK_BASELINE_RETAINED", flow.reasons)

    def test_transitional_region_uses_shrinkage_blend(self) -> None:
        mid = [_creek(f"CRK-M-{i}", "MID", 2.0 + 0.05 * i) for i in range(15)]
        report = calibrate_region_priors(mid, self.global_states)["MID"]
        flow = next(d for d in report.trust_decisions if d.feature_name == "flow_velocity_kts")
        self.assertEqual(flow.trust_mode, TRUST_SHRINK)
        self.assertGreater(flow.local_weight, 0.0)
        self.assertLess(flow.local_weight, 1.0)
        self.assertAlmostEqual(flow.local_weight + flow.global_weight, 1.0, places=9)

    def test_mature_region_reaches_full_trust(self) -> None:
        mature = [_creek(f"CRK-F-{i}", "FULL", 2.2 + 0.1 * (i % 5)) for i in range(40)]
        report = calibrate_region_priors(mature, self.global_states)["FULL"]
        flow = next(d for d in report.trust_decisions if d.feature_name == "flow_velocity_kts")
        self.assertEqual(flow.trust_mode, TRUST_FULL)
        self.assertEqual(flow.local_weight, 1.0)
        self.assertAlmostEqual(flow.blended_mean, flow.local_mean, places=9)

    def test_unbiased_local_variance_uses_bessel_correction(self) -> None:
        import statistics

        values = [2.0 + 0.3 * i for i in range(12)]
        local = WelfordAccumulatorState("flow_velocity_kts", len(values), statistics.fmean(values), 0.0)
        # Recompute M2 through Welford to validate Bessel against statistics.variance.
        acc = FusedStreamingWelford(feature_names=("flow_velocity_kts",))
        acc.update_many([[v] for v in values])
        state = acc.to_states()["flow_velocity_kts"]
        self.assertAlmostEqual(state.sample_variance, statistics.variance(values), places=9)
        decision = build_local_trust_decision(
            "flow_velocity_kts",
            "R",
            self.global_states["flow_velocity_kts"],
            state,
            narrow_creek=False,
            swift_signal=False,
            min_samples_shrink=4,
            min_samples_full=10,
        )
        self.assertAlmostEqual(decision.local_sample_variance, statistics.variance(values), places=9)

    def test_salinity_baseline_shift_preserves_variance(self) -> None:
        base = [23.0 + 0.5 * i for i in range(20)]
        shifted = [v + 12.0 for v in base]
        a = FusedStreamingWelford(feature_names=("salinity_psu",))
        b = FusedStreamingWelford(feature_names=("salinity_psu",))
        a.update_many([[v] for v in base])
        b.update_many([[v] for v in shifted])
        sa, sb = a.to_states()["salinity_psu"], b.to_states()["salinity_psu"]
        self.assertAlmostEqual(sa.variance, sb.variance, places=9)
        self.assertAlmostEqual(sa.sample_variance, sb.sample_variance, places=9)
        self.assertAlmostEqual(sb.mean - sa.mean, 12.0, places=9)


if __name__ == "__main__":
    unittest.main()
