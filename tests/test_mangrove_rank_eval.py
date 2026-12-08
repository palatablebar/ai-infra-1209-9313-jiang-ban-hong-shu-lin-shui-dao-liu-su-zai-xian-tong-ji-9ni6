"""Independent unit tests for mangrove_rank_eval."""

from __future__ import annotations

import unittest

from mangrove_sup_rank.floodtide_rerank.contracts import FinalCreekSlateItem, FloodtideRerankResult
from mangrove_sup_rank.mangrove_rank_eval import (
    compute_dcg,
    compute_ild,
    compute_ndcg,
    evaluate_bench_slices,
    evaluate_live_slate,
)


class TestMangroveRankEval(unittest.TestCase):
    def test_ndcg_ideal_order_equals_one(self) -> None:
        ndcg, status = compute_ndcg([3.0, 2.0, 1.0, 0.0], [3.0, 2.0, 1.0, 0.0], k=4)
        self.assertEqual(status, "OK")
        self.assertAlmostEqual(ndcg, 1.0, places=9)
        self.assertGreater(compute_dcg([3.0, 2.0], 2), compute_dcg([2.0, 3.0], 2))

    def test_empty_positive_slice_returns_none_without_div0(self) -> None:
        ndcg, status = compute_ndcg([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], k=3)
        self.assertIsNone(ndcg)
        self.assertEqual(status, "EMPTY_POSITIVES_SKIPPED")

        ndcg_empty, status_empty = compute_ndcg([], [], k=5)
        self.assertIsNone(ndcg_empty)
        self.assertEqual(status_empty, "EMPTY_PREDICTION_SLATE")

    def test_ild_distinguishes_diverse_vs_monotone_slate(self) -> None:
        diverse = [
            {"flow_band": "slack", "canopy_type": "rhizophora_arch"},
            {"flow_band": "moderate", "canopy_type": "avicennia_open"},
            {"flow_band": "brisk", "canopy_type": "kandelia_tunnel"},
        ]
        monotone = [
            {"flow_band": "moderate", "canopy_type": "rhizophora_arch"},
            {"flow_band": "moderate", "canopy_type": "rhizophora_arch"},
            {"flow_band": "moderate", "canopy_type": "rhizophora_arch"},
        ]
        self.assertAlmostEqual(compute_ild(diverse, k=3), 1.0, places=9)
        self.assertAlmostEqual(compute_ild(monotone, k=3), 0.0, places=9)
        self.assertEqual(compute_ild(diverse[:1], k=3), 0.0)

    def test_evaluate_bench_slices_skips_empty_positive_from_macro_ndcg(self) -> None:
        bench = {
            "bench_id": "BENCH-TEST",
            "k": 3,
            "slices": [
                {
                    "slice_id": "S1",
                    "query_id": "Q1",
                    "paddler_skill": "beginner",
                    "ranked_items": [
                        {"relevance": 3, "flow_band": "slack", "canopy_type": "rhizophora_arch", "in_hazard_window": False, "predicted_prob": 0.9, "empirical_hit": 1},
                        {"relevance": 1, "flow_band": "moderate", "canopy_type": "avicennia_open", "in_hazard_window": False, "predicted_prob": 0.6, "empirical_hit": 1},
                    ],
                    "ideal_relevances": [3, 1],
                },
                {
                    "slice_id": "S2-EMPTY",
                    "query_id": "Q2",
                    "paddler_skill": "advanced",
                    "ranked_items": [
                        {"relevance": 0, "flow_band": "slack", "canopy_type": "rhizophora_arch", "in_hazard_window": True, "predicted_prob": 0.2, "empirical_hit": 0},
                    ],
                    "ideal_relevances": [0],
                },
            ],
        }
        rep = evaluate_bench_slices(bench)
        self.assertEqual(rep.total_slices, 2)
        self.assertEqual(rep.non_empty_slices, 1)
        self.assertEqual(rep.empty_positive_slices, 1)
        self.assertAlmostEqual(rep.macro_ndcg_at_k, 1.0, places=9)
        self.assertAlmostEqual(rep.mean_window_compliance, 0.5, places=6)

    def test_evaluate_live_slate_computes_metrics(self) -> None:
        slate = (
            FinalCreekSlateItem(1, "C1", "C1", "slack", "rhizophora_arch", 3.0, 0.9, 3.3, 10.0, 0.85, 1),
            FinalCreekSlateItem(2, "C2", "C2", "moderate", "avicennia_open", 2.5, 0.8, 2.7, 20.0, 0.65, 2),
        )
        rr = FloodtideRerankResult("REQ-LIVE", "h1", False, "2026-12-07T07:30:00Z", "2026-12-07T08:30:00Z", slate, (), 1)
        metrics = evaluate_live_slate(rr, {"C1": 3.0, "C2": 1.0}, k=2)
        self.assertEqual(metrics.status_code, "OK")
        self.assertAlmostEqual(metrics.ndcg_at_k, 1.0, places=9)
        self.assertAlmostEqual(metrics.ild_at_k, 1.0, places=9)

    def test_invalid_cutoff_k_returns_status_code(self) -> None:
        ndcg, status = compute_ndcg([1.0], [1.0], k=0)
        self.assertIsNone(ndcg)
        self.assertEqual(status, "INVALID_CUTOFF_K")


if __name__ == "__main__":
    unittest.main()
