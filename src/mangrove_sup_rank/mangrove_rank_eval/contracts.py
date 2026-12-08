"""Contracts for offline NDCG@k, ILD diversity, ECE calibration, and window compliance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SliceEvalMetrics:
    """Evaluation metrics for a single query or skill-tier slice."""

    slice_id: str
    query_id: str
    paddler_skill: str
    k: int
    ndcg_at_k: float | None
    ild_at_k: float
    window_compliance_rate: float
    ece: float
    empty_positive_slice: bool
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_id": self.slice_id,
            "query_id": self.query_id,
            "paddler_skill": self.paddler_skill,
            "k": self.k,
            "ndcg_at_k": None if self.ndcg_at_k is None else round(self.ndcg_at_k, 6),
            "ild_at_k": round(self.ild_at_k, 6),
            "window_compliance_rate": round(self.window_compliance_rate, 6),
            "ece": round(self.ece, 6),
            "empty_positive_slice": self.empty_positive_slice,
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class EvalBenchReport:
    """Aggregated offline benchmark evaluation report across slices."""

    bench_id: str
    k: int
    total_slices: int
    non_empty_slices: int
    empty_positive_slices: int
    macro_ndcg_at_k: float
    macro_ild_at_k: float
    mean_window_compliance: float
    mean_ece: float
    slices: tuple[SliceEvalMetrics, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bench_id": self.bench_id,
            "k": self.k,
            "total_slices": self.total_slices,
            "non_empty_slices": self.non_empty_slices,
            "empty_positive_slices": self.empty_positive_slices,
            "macro_ndcg_at_k": round(self.macro_ndcg_at_k, 6),
            "macro_ild_at_k": round(self.macro_ild_at_k, 6),
            "mean_window_compliance": round(self.mean_window_compliance, 6),
            "mean_ece": round(self.mean_ece, 6),
            "slices": [s.to_dict() for s in self.slices],
        }
