"""Contracts for flow-band largest-remainder quotas and sliding-window diversity scatter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

BAND_ORDER: tuple[str, ...] = ("slack", "moderate", "brisk", "swift")


@dataclass(frozen=True)
class QuotaAllocation:
    """Conserved integer quota allocation across flow-speed bands."""

    slate_size: int
    raw_shares: dict[str, float]
    allocated_counts: dict[str, int]
    total_allocated: int
    conservation_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "slate_size": self.slate_size,
            "raw_shares": dict(self.raw_shares),
            "allocated_counts": dict(self.allocated_counts),
            "total_allocated": self.total_allocated,
            "conservation_verified": self.conservation_verified,
        }


@dataclass(frozen=True)
class DiversifiedCreekItem:
    """Creek candidate positioned inside the diversity-scattered slate."""

    position: int
    creek_id: str
    creek_name: str
    flow_band: str
    canopy_type: str
    safety_score: float
    calibrated_prob: float
    diversity_penalty: float
    diversified_score: float
    telemetry_epoch_s: float
    exposure_rank: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "creek_id": self.creek_id,
            "creek_name": self.creek_name,
            "flow_band": self.flow_band,
            "canopy_type": self.canopy_type,
            "safety_score": round(self.safety_score, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "diversity_penalty": round(self.diversity_penalty, 6),
            "diversified_score": round(self.diversified_score, 6),
            "exposure_rank": self.exposure_rank,
        }


@dataclass(frozen=True)
class DiversityMixResult:
    """Output of flow-band quota mixing and sliding-window canopy scatter."""

    request_id: str
    config_hash: str
    quota_plan: QuotaAllocation
    slated: tuple[DiversifiedCreekItem, ...]
    overflow: tuple[DiversifiedCreekItem, ...]
    max_flow_band_streak: int
    max_canopy_streak: int
    band_distribution: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "quota_plan": self.quota_plan.to_dict(),
            "slated_count": len(self.slated),
            "overflow_count": len(self.overflow),
            "max_flow_band_streak": self.max_flow_band_streak,
            "max_canopy_streak": self.max_canopy_streak,
            "band_distribution": dict(self.band_distribution),
            "slated": [item.to_dict() for item in self.slated],
            "overflow": [item.to_dict() for item in self.overflow],
        }
