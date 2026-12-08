"""Unit tests for canonical velocity-unit handling and unit-invariant flow-band classification."""

from __future__ import annotations

import math
import unittest

from mangrove_sup_rank.paddler_ctx_prep import (
    VelocityUnitError,
    canonicalize_velocity_unit,
    intake_creek_candidates,
    knots_to,
    to_knots,
)
from mangrove_sup_rank.current_welford_norm import classify_flow_band

MS_TO_KTS = 3600.0 / 1852.0
KMH_TO_KTS = 1000.0 / 1852.0


def _candidate(cid: str, flow_field: dict) -> dict:
    base = {
        "creek_id": cid,
        "creek_name": cid,
        "salinity_psu": 24.0,
        "depth_m": 1.6,
        "wind_shear_kts": 0.7,
        "canopy_type": "rhizophora_arch",
        "channel_width_m": 11.0,
        "min_board_ft": 9.5,
        "max_board_ft": 13.0,
        "skill_floor": "beginner",
        "base_relevance_logit": 2.0,
        "telemetry_updated_utc": "2026-12-07T07:10:00Z",
    }
    base.update(flow_field)
    return base


def _request(candidates: list[dict]) -> dict:
    return {
        "request_id": "REQ-UNIT-01",
        "paddler_context": {
            "leader_id": "LDR-UNIT",
            "skill_level": "intermediate",
            "board_length_ft": 11.5,
            "group_size": 4,
            "departure_utc": "2026-12-07T07:30:00Z",
            "trip_duration_minutes": 60,
        },
        "candidates": candidates,
    }


class TestVelocityUnits(unittest.TestCase):
    def test_si_factors_are_exact_nautical_definitions(self) -> None:
        self.assertAlmostEqual(MS_TO_KTS * 0.5144444444444445, 1.0, places=9)
        self.assertAlmostEqual(to_knots(1.0, "m/s"), MS_TO_KTS, places=12)
        self.assertAlmostEqual(to_knots(1.0, "km/h"), KMH_TO_KTS, places=12)

    def test_unit_aliases_resolve_to_canonical_keys(self) -> None:
        self.assertEqual(canonicalize_velocity_unit("knots"), "kts")
        self.assertEqual(canonicalize_velocity_unit("m.s-1"), "m_s")
        self.assertEqual(canonicalize_velocity_unit("kph"), "km_h")
        self.assertEqual(canonicalize_velocity_unit(None), "kts")
        with self.assertRaises(VelocityUnitError):
            canonicalize_velocity_unit("furlongs_per_fortnight")

    def test_round_trip_conversion_recovers_knots(self) -> None:
        for knots in (0.0, 0.8, 1.8, 3.0, 3.45):
            self.assertAlmostEqual(to_knots(knots_to(knots, "m/s"), "m/s"), knots, places=12)
            self.assertAlmostEqual(to_knots(knots_to(knots, "km/h"), "km/h"), knots, places=12)

    def test_same_physical_reading_same_flow_band_across_units(self) -> None:
        # Threshold-crossing readings must classify identically regardless of reporting unit.
        for knots in (0.8, 1.8, 3.0, 0.62, 2.65):
            band_kts = classify_flow_band(knots)
            band_ms = classify_flow_band(to_knots(knots_to(knots, "m/s"), "m/s"))
            band_kmh = classify_flow_band(to_knots(knots_to(knots, "km/h"), "km/h"))
            self.assertEqual(band_kts, band_ms)
            self.assertEqual(band_kts, band_kmh)

    def test_intake_canonicalizes_ms_and_kmh_to_knots(self) -> None:
        knots = 2.65
        payload = _request(
            [
                _candidate("CRK-KTS", {"flow_velocity_kts": knots}),
                _candidate("CRK-MS", {"flow_velocity": knots_to(knots, "m/s"), "flow_velocity_unit": "m/s"}),
                _candidate("CRK-KMH", {"flow_velocity": knots_to(knots, "km/h"), "flow_velocity_unit": "km/h"}),
            ]
        )
        result = intake_creek_candidates(payload)
        by_id = {c.creek_id: c for c in result.accepted}
        for cid in ("CRK-KTS", "CRK-MS", "CRK-KMH"):
            self.assertAlmostEqual(by_id[cid].flow_velocity_kts, knots, places=9)
        self.assertEqual(by_id["CRK-MS"].flow_velocity_unit, "m_s")
        self.assertEqual(by_id["CRK-KMH"].flow_velocity_raw, knots_to(knots, "km/h"))

    def test_unsupported_unit_quarantines_reading(self) -> None:
        payload = _request(
            [_candidate("CRK-BAD", {"flow_velocity": 1.0, "flow_velocity_unit": "mach"})]
        )
        result = intake_creek_candidates(payload)
        self.assertEqual(len(result.accepted), 0)
        self.assertIn("UNSUPPORTED_VELOCITY_UNIT:mach", result.quarantined[0].reason_codes)


if __name__ == "__main__":
    unittest.main()
