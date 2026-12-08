"""Independent unit tests for current_welford_norm."""

from __future__ import annotations

import math
import unittest

from mangrove_sup_rank.current_welford_norm import (
    classify_flow_band,
    decimal_welford_oracle,
    normalize_creek_features,
)
from mangrove_sup_rank.current_welford_norm.service import welford_one_pass
from mangrove_sup_rank.paddler_ctx_prep import intake_creek_candidates


def _build_intake(velocities: list[float], salinities: list[float], include_pad: bool = False):
    creeks = []
    for i, (v, s) in enumerate(zip(velocities, salinities)):
        creeks.append(
            {
                "creek_id": f"CRK-{i:02d}",
                "flow_velocity_kts": v,
                "salinity_psu": s,
                "depth_m": 1.5 + 0.1 * i,
                "wind_shear_kts": 0.6 + 0.05 * i,
                "canopy_type": "rhizophora_arch",
                "channel_width_m": 12.0,
                "min_board_ft": 9.5,
                "max_board_ft": 13.0,
                "skill_floor": "beginner",
                "base_relevance_logit": 2.0,
                "telemetry_updated_utc": "2026-12-07T07:00:00Z",
            }
        )
    if include_pad:
        creeks.append({"creek_id": "__PAD_0__", "is_pad": True})
        creeks.append({"creek_id": "__PAD_1__", "is_pad": True})
    return intake_creek_candidates(
        {
            "request_id": "REQ-NORM-01",
            "paddler_context": {
                "leader_id": "LDR-NORM",
                "skill_level": "intermediate",
                "board_length_ft": 11.5,
                "group_size": 4,
                "departure_utc": "2026-12-07T07:30:00Z",
                "trip_duration_minutes": 60,
            },
            "candidates": creeks,
        }
    )


class TestCurrentWelfordNorm(unittest.TestCase):
    def test_welford_cancellation_and_zero_variance_floor(self) -> None:
        # Large constant baseline (1e5) + tiny perturbation (catastrophic cancellation test)
        # coupled with constant flow_velocity_kts (zero-variance div0 test)
        salinities = [100000.0 + 1e-4 * i for i in range(1, 8)]
        velocities = [1.45] * 7
        intake = _build_intake(velocities, salinities)
        report = normalize_creek_features(intake, freeze_priors=False, eps=1e-8)

        self.assertIn("flow_velocity_kts", report.zero_variance_features)
        for item in report.normalized:
            self.assertTrue(math.isfinite(item.z_flow_velocity))
            self.assertEqual(item.z_flow_velocity, 0.0)
            self.assertTrue(math.isfinite(item.z_salinity))
            self.assertTrue(item.variance_floor_triggered)

        oracle_mean, oracle_var, oracle_std = decimal_welford_oracle(salinities, eps=1e-8)
        st = report.feature_states["salinity_psu"]
        self.assertLess(abs(st.mean - oracle_mean), 1e-8)
        self.assertLess(abs(st.variance - oracle_var), 1e-10)
        self.assertLess(abs(st.std - oracle_std), 1e-8)

    def test_naive_two_moment_formula_fails_where_welford_succeeds(self) -> None:
        # Demonstrate that naive E[x^2] - E[x]^2 can suffer cancellation on shifted values
        vals = [1e8 + 1.0, 1e8 + 2.0, 1e8 + 3.0, 1e8 + 4.0]
        naive_mean = sum(vals) / len(vals)
        naive_sq_mean = sum(x * x for x in vals) / len(vals)
        naive_var = naive_sq_mean - naive_mean * naive_mean
        welford_state = welford_one_pass(vals, "salinity_psu", eps=1e-8)
        oracle_mean, oracle_var, _ = decimal_welford_oracle(vals, eps=1e-8)

        self.assertLess(abs(welford_state.variance - oracle_var), 1e-6)
        self.assertLess(abs(welford_state.mean - oracle_mean), 1e-6)
        self.assertGreater(abs(naive_var - oracle_var), 0.1)

    def test_frozen_priors_produce_batch_invariant_z_scores(self) -> None:
        priors = {
            "flow_velocity_kts": {"count": 48, "mean": 1.45, "m2": 26.88, "eps": 1e-8},
            "salinity_psu": {"count": 48, "mean": 23.8, "m2": 720.0, "eps": 1e-8},
            "depth_m": {"count": 48, "mean": 1.65, "m2": 18.4, "eps": 1e-8},
            "wind_shear_kts": {"count": 48, "mean": 1.15, "m2": 14.2, "eps": 1e-8},
        }
        single = _build_intake([1.25], [25.0], include_pad=False)
        batched = _build_intake([1.25, 2.8, 0.5, 3.6], [25.0, 31.0, 18.0, 33.0], include_pad=True)

        rep_single = normalize_creek_features(single, priors=priors, freeze_priors=True)
        rep_batch = normalize_creek_features(batched, priors=priors, freeze_priors=True)

        self.assertEqual(rep_single.normalized[0].z_flow_velocity, rep_batch.normalized[0].z_flow_velocity)
        self.assertEqual(rep_single.normalized[0].z_salinity, rep_batch.normalized[0].z_salinity)
        self.assertEqual(rep_single.normalized[0].z_l2_norm, rep_batch.normalized[0].z_l2_norm)

    def test_padding_slots_excluded_from_batch_welford_calibration(self) -> None:
        clean = _build_intake([0.6, 1.4, 2.2], [20.0, 24.0, 28.0], include_pad=False)
        with_pad = _build_intake([0.6, 1.4, 2.2], [20.0, 24.0, 28.0], include_pad=True)

        rep_clean = normalize_creek_features(clean, freeze_priors=False)
        rep_pad = normalize_creek_features(with_pad, freeze_priors=False)

        self.assertEqual(rep_clean.feature_states["flow_velocity_kts"].count, 3)
        self.assertEqual(rep_pad.feature_states["flow_velocity_kts"].count, 3)
        self.assertAlmostEqual(
            rep_clean.normalized[1].z_flow_velocity,
            rep_pad.normalized[1].z_flow_velocity,
            places=12,
        )

    def test_flow_band_classification_boundaries(self) -> None:
        self.assertEqual(classify_flow_band(0.8), "slack")
        self.assertEqual(classify_flow_band(0.81), "moderate")
        self.assertEqual(classify_flow_band(1.8), "moderate")
        self.assertEqual(classify_flow_band(1.81), "brisk")
        self.assertEqual(classify_flow_band(3.0), "brisk")
        self.assertEqual(classify_flow_band(3.01), "swift")

    def test_invalid_eps_rejected(self) -> None:
        with self.assertRaises(ValueError):
            welford_one_pass([1.0, 2.0], "flow_velocity_kts", eps=0.0)


if __name__ == "__main__":
    unittest.main()
