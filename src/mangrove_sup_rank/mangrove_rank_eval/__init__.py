"""Offline ranking quality, diversity ILD, and floodtide window compliance evaluation."""

from __future__ import annotations

from .contracts import EvalBenchReport, SliceEvalMetrics
from .service import (
    compute_dcg,
    compute_ild,
    compute_ndcg,
    evaluate_bench_slices,
    evaluate_live_slate,
)

__all__ = [
    "EvalBenchReport",
    "SliceEvalMetrics",
    "compute_dcg",
    "compute_ild",
    "compute_ndcg",
    "evaluate_bench_slices",
    "evaluate_live_slate",
]
