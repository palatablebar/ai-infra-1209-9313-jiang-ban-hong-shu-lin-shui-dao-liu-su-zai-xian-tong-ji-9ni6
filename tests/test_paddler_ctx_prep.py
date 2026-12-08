"""Independent unit tests for paddler_ctx_prep."""

from __future__ import annotations

import math
import unittest

from mangrove_sup_rank.paddler_ctx_prep import (
    intake_creek_candidates,
    prepare_paddler_context,
)


def _base_request() -> dict:
    return {
        "request_id": "REQ-CTX-01",
        "paddler_context": {
            "leader_id": "LDR-01",
            "skill_level": "intermediate",
            "board_length_ft": 11.5,
            "group_size": 5,
            "departure_utc": "2026-12-07T15:30:00+08:00",
            "trip_duration_minutes": 60,
            "preferred_canopies": ["rhizophora_arch", "unknown_tree"],
        },
        "candidates": [
            {
                "creek_id": "CRK-A",
                "creek_name": "东寨港西支",
                "flow_velocity_kts": 1.1,
                "salinity_psu": 22.0,
                "depth_m": 1.5,
                "wind_shear_kts": 0.6,
                "canopy_type": "rhizophora_arch",
                "channel_width_m": 11.0,
                "min_board_ft": 10.0,
                "max_board_ft": 13.0,
                "skill_floor": "beginner",
                "base_relevance_logit": 2.4,
                "telemetry_updated_utc": "2026-12-07T07:15:00Z",
                "exposure_rank": 1,
            }
        ],
    }


class TestPaddlerCtxPrep(unittest.TestCase):
    def test_valid_paddler_timezone_normalized_to_utc(self) -> None:
        ctx = prepare_paddler_context(_base_request()["paddler_context"])
        self.assertEqual(ctx.departure_utc, "2026-12-07T07:30:00Z")
        self.assertEqual(ctx.trip_end_epoch_s - ctx.departure_epoch_s, 3600.0)
        self.assertEqual(ctx.preferred_canopies, ("rhizophora_arch",))

    def test_invalid_board_length_and_skill_rejected(self) -> None:
        bad = _base_request()["paddler_context"]
        bad["board_length_ft"] = 22.0
        with self.assertRaises(ValueError):
            prepare_paddler_context(bad)

        bad2 = _base_request()["paddler_context"]
        bad2["skill_level"] = "grandmaster"
        with self.assertRaises(ValueError):
            prepare_paddler_context(bad2)

    def test_quarantines_board_mismatch_and_skill_floor_exceeded(self) -> None:
        req = _base_request()
        req["candidates"].append(
            {
                "creek_id": "CRK-LONG",
                "flow_velocity_kts": 1.5,
                "salinity_psu": 24.0,
                "depth_m": 1.4,
                "wind_shear_kts": 0.5,
                "canopy_type": "avicennia_open",
                "channel_width_m": 8.0,
                "min_board_ft": 12.6,
                "max_board_ft": 14.0,
                "skill_floor": "advanced",
                "base_relevance_logit": 3.0,
                "telemetry_updated_utc": "2026-12-07T07:00:00Z",
            }
        )
        res = intake_creek_candidates(req)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(len(res.quarantined), 1)
        reasons = res.quarantined[0].reason_codes
        self.assertIn("BOARD_LENGTH_MISMATCH", reasons)
        self.assertIn("SKILL_FLOOR_EXCEEDED", reasons)

    def test_quarantines_non_finite_and_negative_hydrology(self) -> None:
        req = _base_request()
        req["candidates"].append(
            {
                "creek_id": "CRK-NAN",
                "flow_velocity_kts": math.nan,
                "salinity_psu": -3.0,
                "depth_m": 0.0,
                "wind_shear_kts": 0.2,
                "canopy_type": "kandelia_tunnel",
                "channel_width_m": 9.0,
                "min_board_ft": 9.5,
                "max_board_ft": 12.6,
                "skill_floor": "beginner",
                "base_relevance_logit": 1.0,
                "telemetry_updated_utc": "2026-12-07T07:00:00Z",
            }
        )
        res = intake_creek_candidates(req)
        self.assertEqual(len(res.quarantined), 1)
        reasons = res.quarantined[0].reason_codes
        self.assertIn("NON_FINITE_FLOW_VELOCITY_KTS", reasons)
        self.assertIn("NEGATIVE_SALINITY", reasons)
        self.assertIn("NON_POSITIVE_DEPTH", reasons)

    def test_deduplicates_duplicate_creek_ids(self) -> None:
        req = _base_request()
        dup = dict(req["candidates"][0])
        req["candidates"].append(dup)
        res = intake_creek_candidates(req)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(len(res.quarantined), 1)
        self.assertIn("DUPLICATE_CREEK_ID", res.quarantined[0].reason_codes)

    def test_preserves_pad_slots_separately(self) -> None:
        req = _base_request()
        req["candidates"].append({"creek_id": "__PAD_0__", "is_pad": True})
        req["candidates"].append({"creek_id": "__PAD_1__", "is_pad": True})
        res = intake_creek_candidates(req)
        self.assertEqual(res.pad_count, 2)
        self.assertEqual(len(res.accepted), 3)
        self.assertFalse(res.accepted[0].is_pad)
        self.assertTrue(res.accepted[1].is_pad)
        self.assertTrue(res.accepted[2].is_pad)


if __name__ == "__main__":
    unittest.main()
