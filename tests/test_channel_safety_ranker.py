"""Independent unit tests for channel_safety_ranker."""

from __future__ import annotations

import math
import unittest

from mangrove_sup_rank.channel_safety_ranker import (
    ChannelSafetyCache,
    compute_ece,
    decimal_logsumexp_softmax_oracle,
    fit_temperature_scaling,
    helmholtz_free_energy,
    rank_creek_candidates,
    shifted_logsumexp,
    shifted_softmax,
)
from mangrove_sup_rank.current_welford_norm import normalize_creek_features
from mangrove_sup_rank.paddler_ctx_prep import intake_creek_candidates

FROZEN_PRIORS = {
    "flow_velocity_kts": {"count": 48, "mean": 1.45, "m2": 26.88, "eps": 1e-8},
    "salinity_psu": {"count": 48, "mean": 23.8, "m2": 720.0, "eps": 1e-8},
    "depth_m": {"count": 48, "mean": 1.65, "m2": 18.4, "eps": 1e-8},
    "wind_shear_kts": {"count": 48, "mean": 1.15, "m2": 14.2, "eps": 1e-8},
}


def _make_payload(creeks: list[dict], req_id: str = "REQ-RANK-01") -> dict:
    return {
        "request_id": req_id,
        "paddler_context": {
            "leader_id": "LDR-RANK",
            "skill_level": "intermediate",
            "board_length_ft": 11.5,
            "group_size": 4,
            "departure_utc": "2026-12-07T07:30:00Z",
            "trip_duration_minutes": 60,
            "preferred_canopies": ["rhizophora_arch"],
        },
        "candidates": creeks,
    }


def _normal_creek(cid: str, logit: float = 2.5, flow: float = 1.3, sal: float = 24.0, wind: float = 0.8) -> dict:
    return {
        "creek_id": cid,
        "creek_name": cid,
        "flow_velocity_kts": flow,
        "salinity_psu": sal,
        "depth_m": 1.65,
        "wind_shear_kts": wind,
        "canopy_type": "rhizophora_arch",
        "channel_width_m": 12.0,
        "min_board_ft": 10.0,
        "max_board_ft": 13.0,
        "skill_floor": "beginner",
        "base_relevance_logit": logit,
        "telemetry_updated_utc": "2026-12-07T07:10:00Z",
    }


class TestChannelSafetyRanker(unittest.TestCase):
    def test_shifted_softmax_extreme_logits_parity(self) -> None:
        logits_pos = [500.0, 498.5, -500.0, 499.0]
        logits_neg = [-500.0, -501.5, -499.0]

        for logits in (logits_pos, logits_neg):
            lse = shifted_logsumexp([x / 1.65 for x in logits])
            probs = shifted_softmax(logits, temperature=1.65)
            oracle_lse, oracle_probs = decimal_logsumexp_softmax_oracle(logits, temperature=1.65)

            self.assertTrue(math.isfinite(lse))
            self.assertLess(abs(lse - oracle_lse), 1e-6)
            self.assertAlmostEqual(sum(probs), 1.0, places=9)
            for p, op in zip(probs, oracle_probs):
                self.assertTrue(math.isfinite(p))
                self.assertLess(abs(p - op), 1e-6)

    def test_temperature_calibration_and_ood_rejection(self) -> None:
        # Overconfident uncalibrated logits vs empirical binary hits
        cal_logits = [3.5, 3.2, 2.8, 2.5, 1.9, -2.2, -3.0, -3.8]
        cal_labels = [1, 0, 1, 0, 1, 0, 0, 0]
        fit = fit_temperature_scaling(cal_logits, cal_labels)
        self.assertGreater(fit.temperature, 1.0)
        self.assertLessEqual(fit.ece_after, fit.ece_before)

        # Synthetic OOD estuary candidate with extreme velocity/salinity/wind yet high base logit=12.0
        in_dist = _normal_creek("CRK-SAFE", logit=2.8, flow=1.35, sal=23.5, wind=0.7)
        ood_creek = _normal_creek("CRK-OOD", logit=12.0, flow=6.8, sal=58.0, wind=9.2)
        intake = intake_creek_candidates(_make_payload([in_dist, ood_creek]))
        norm = normalize_creek_features(intake, priors=FROZEN_PRIORS, freeze_priors=True)
        res = rank_creek_candidates(
            intake,
            norm,
            config_hash="cfg-v1",
            calibration={"temperature": fit.temperature, "ood_energy_threshold": 6.5, "ood_z_norm_limit": 5.5},
        )

        self.assertEqual([c.creek_id for c in res.ranked_eligible], ["CRK-SAFE"])
        self.assertEqual([c.creek_id for c in res.ood_rejected], ["CRK-OOD"])
        self.assertEqual(res.ood_rejected[0].ood_reason, "OOD_HYDRO_ENVELOPE")
        self.assertGreater(res.ood_rejected[0].helmholtz_energy, 6.5)

    def test_batch_invariance_with_padding_slots(self) -> None:
        target = _normal_creek("CRK-TARGET", logit=3.1, flow=1.2, sal=23.0, wind=0.75)
        intake_1 = intake_creek_candidates(_make_payload([target], req_id="REQ-B1"))
        norm_1 = normalize_creek_features(intake_1, priors=FROZEN_PRIORS, freeze_priors=True)
        res_1 = rank_creek_candidates(intake_1, norm_1, config_hash="cfg-v1")

        # Mixed length batch with 4 extra creeks and 3 dynamic padding slots
        mixed = [
            target,
            _normal_creek("CRK-EXTRA-1", logit=1.5, flow=0.5, sal=19.0, wind=0.4),
            _normal_creek("CRK-EXTRA-2", logit=4.2, flow=2.4, sal=28.0, wind=1.4),
            _normal_creek("CRK-EXTRA-3", logit=-1.0, flow=3.1, sal=31.0, wind=1.6),
            {"creek_id": "__PAD_0__", "is_pad": True},
            {"creek_id": "__PAD_1__", "is_pad": True},
            {"creek_id": "__PAD_2__", "is_pad": True},
        ]
        intake_8 = intake_creek_candidates(_make_payload(mixed, req_id="REQ-B8"))
        norm_8 = normalize_creek_features(intake_8, priors=FROZEN_PRIORS, freeze_priors=True)
        res_8 = rank_creek_candidates(intake_8, norm_8, config_hash="cfg-v1")

        self.assertEqual(res_8.pad_masked_count, 3)
        score_1 = res_1.ranked_eligible[0]
        score_8 = next(item for item in res_8.ranked_eligible if item.creek_id == "CRK-TARGET")
        self.assertLess(abs(score_1.safety_score - score_8.safety_score), 1e-9)
        self.assertLess(abs(score_1.calibrated_prob - score_8.calibrated_prob), 1e-9)
        self.assertLess(abs(score_1.helmholtz_energy - score_8.helmholtz_energy), 1e-9)

    def test_config_hash_cache_invalidation_in_ranker(self) -> None:
        cache = ChannelSafetyCache()
        intake = intake_creek_candidates(_make_payload([_normal_creek("CRK-A")]))
        norm = normalize_creek_features(intake, priors=FROZEN_PRIORS, freeze_priors=True)

        r1 = rank_creek_candidates(intake, norm, config_hash="hash-v1", cache=cache)
        r2 = rank_creek_candidates(intake, norm, config_hash="hash-v1", cache=cache)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        evicted = cache.invalidate_except("hash-v2")
        self.assertEqual(evicted, 1)
        r3 = rank_creek_candidates(intake, norm, config_hash="hash-v2", cache=cache)
        self.assertFalse(r3.cache_hit)

    def test_helmholtz_free_energy_monotone_for_collapse(self) -> None:
        e_in = helmholtz_free_energy([1.5, 1.2], temperature=1.5)
        e_ood = helmholtz_free_energy([-6.0, -7.5], temperature=1.5)
        self.assertLess(e_in, 0.0)
        self.assertGreater(e_ood, 5.0)

    def test_ece_perfect_vs_miscalibrated(self) -> None:
        ece_perfect = compute_ece([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0], num_bins=5)
        ece_bad = compute_ece([0.99, 0.99, 0.99, 0.99], [0, 0, 1, 0], num_bins=5)
        self.assertLess(ece_perfect, 0.15)
        self.assertGreater(ece_bad, 0.65)


if __name__ == "__main__":
    unittest.main()
