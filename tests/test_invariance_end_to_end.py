"""End-to-end invariance tests: unit/batch consistency and auditable trust decisions."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mangrove_sup_rank.paddler_ctx_prep import knots_to
from mangrove_sup_rank.pipeline import MangroveSupPipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MS_TO_KTS = 3600.0 / 1852.0
KMH_TO_KTS = 1000.0 / 1852.0


def _load_base() -> dict:
    payload = json.loads((PROJECT_ROOT / "sample_data" / "creek_candidates_normal.json").read_text())
    for creek in payload["candidates"]:
        creek["region_id"] = "DONGZHAI"
    return payload


def _reunit(payload: dict, unit: str | None) -> dict:
    cloned = json.loads(json.dumps(payload))
    for creek in cloned["candidates"]:
        knots = creek.pop("flow_velocity_kts")
        if unit is None:
            creek["flow_velocity_kts"] = knots
        else:
            creek["flow_velocity"] = knots_to(knots, unit)
            creek["flow_velocity_unit"] = unit
    return cloned


class TestRankingInvariance(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.pipeline = MangroveSupPipeline(db_path=Path(self.tmp.name) / "invariance.sqlite")
        self.base = _load_base()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _bands(self, result: dict):
        return [(n["creek_id"], n["flow_band"]) for n in result["normalization"]["normalized"]]

    def _order(self, result: dict):
        return [f["creek_id"] for f in result["floodtide_rerank"]["final_slate"]]

    def _scores(self, result: dict):
        return {s["creek_id"]: s["safety_score"] for s in result["safety_ranking"]["ranked_eligible"]}

    def test_unit_change_keeps_band_score_and_order(self) -> None:
        r_kts = self.pipeline.run_ranking(_reunit(self.base, None))
        r_ms = self.pipeline.run_ranking(_reunit(self.base, "m/s"))
        r_kmh = self.pipeline.run_ranking(_reunit(self.base, "km/h"))

        self.assertEqual(self._bands(r_kts), self._bands(r_ms))
        self.assertEqual(self._bands(r_kts), self._bands(r_kmh))
        self.assertEqual(self._order(r_kts), self._order(r_ms))
        self.assertEqual(self._order(r_kts), self._order(r_kmh))
        scores_kts, scores_ms, scores_kmh = self._scores(r_kts), self._scores(r_ms), self._scores(r_kmh)
        for creek_id in scores_kts:
            self.assertLess(abs(scores_kts[creek_id] - scores_ms[creek_id]), 1e-9)
            self.assertLess(abs(scores_kts[creek_id] - scores_kmh[creek_id]), 1e-9)

    def test_split_batches_preserve_gated_narrow_creek_scores(self) -> None:
        def narrow_payload(count: int, region: str = "NARROW") -> dict:
            return {
                "request_id": f"REQ-{region}-{count}",
                "paddler_context": {
                    "leader_id": "LDR-N",
                    "skill_level": "intermediate",
                    "board_length_ft": 11.5,
                    "group_size": 4,
                    "departure_utc": "2026-12-07T07:30:00Z",
                    "trip_duration_minutes": 60,
                },
                "candidates": [
                    {
                        "creek_id": f"CRK-{region}-{i}",
                        "flow_velocity_kts": 1.3,
                        "salinity_psu": 24.0 + 0.2 * i,
                        "depth_m": 1.6,
                        "wind_shear_kts": 0.7,
                        "canopy_type": "rhizophora_arch",
                        "channel_width_m": 3.2,
                        "min_board_ft": 9.5,
                        "max_board_ft": 13.0,
                        "skill_floor": "beginner",
                        "base_relevance_logit": 2.0,
                        "telemetry_updated_utc": "2026-12-07T07:10:00Z",
                        "region_id": region,
                    }
                    for i in range(count)
                ],
            }

        whole = self.pipeline.run_ranking(narrow_payload(3))
        partial = self.pipeline.run_ranking(narrow_payload(2))
        z_whole = {n["creek_id"]: n["z_salinity"] for n in whole["normalization"]["normalized"]}
        z_partial = {n["creek_id"]: n["z_salinity"] for n in partial["normalization"]["normalized"]}
        for shared in set(z_whole) & set(z_partial):
            self.assertEqual(z_whole[shared], z_partial[shared])
        # Thin narrow creeks stay eligible rather than being sealed on sparse local evidence.
        self.assertEqual(len(whole["safety_ranking"]["ood_rejected"]), 0)

    def test_trust_rationale_is_in_normalization_and_journal(self) -> None:
        result = self.pipeline.run_ranking(self.base, record_journal=True)
        trust = result["normalization"]["region_trust"]
        self.assertTrue(trust)
        decisions = trust[0]["trust_decisions"]
        self.assertTrue(all("reasons" in d and d["reasons"] for d in decisions))

        entry = result["journal_entry"]
        self.assertIn("local_trust_evidence", entry["payload"])
        self.assertEqual(
            entry["payload"]["local_trust_evidence"][0]["region_id"],
            trust[0]["region_id"],
        )
        # The evidence is hash-chain bound, so tampering breaks verification.
        self.assertTrue(self.pipeline.verify_journal()["valid"])


if __name__ == "__main__":
    unittest.main()
