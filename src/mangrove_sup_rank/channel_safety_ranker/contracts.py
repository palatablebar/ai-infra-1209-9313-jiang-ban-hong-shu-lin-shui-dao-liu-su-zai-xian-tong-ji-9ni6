"""Contracts for single-sample safety ranking, temperature calibration, and OOD gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_WEIGHTS: dict[str, float] = {
    "base_logit": 0.55,
    "flow_fit": 0.35,
    "salinity_stability": 0.15,
    "depth_clearance": 0.25,
    "wind_shear_penalty": -0.30,
    "board_match_bonus": 0.28,
    "skill_headroom_bonus": 0.22,
}

DEFAULT_CALIBRATION: dict[str, float] = {
    "temperature": 1.65,
    "ood_energy_threshold": 6.5,
    "ood_z_norm_limit": 5.5,
    "safety_prob_floor": 0.18,
}


@dataclass(frozen=True)
class RankedCreekScore:
    """Fine-ranking output for a single creek candidate."""

    creek_id: str
    creek_name: str
    flow_band: str
    canopy_type: str
    raw_logit: float
    safety_score: float
    calibrated_prob: float
    slate_attention_weight: float
    helmholtz_energy: float
    z_l2_norm: float
    ood_rejected: bool
    ood_reason: str | None
    preferred_canopy_hit: bool
    telemetry_epoch_s: float
    exposure_rank: int
    is_pad: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "creek_id": self.creek_id,
            "creek_name": self.creek_name,
            "flow_band": self.flow_band,
            "canopy_type": self.canopy_type,
            "raw_logit": round(self.raw_logit, 6),
            "safety_score": round(self.safety_score, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "slate_attention_weight": round(self.slate_attention_weight, 8),
            "helmholtz_energy": round(self.helmholtz_energy, 6),
            "z_l2_norm": round(self.z_l2_norm, 6),
            "ood_rejected": self.ood_rejected,
            "ood_reason": self.ood_reason,
            "preferred_canopy_hit": self.preferred_canopy_hit,
            "exposure_rank": self.exposure_rank,
            "is_pad": self.is_pad,
        }


@dataclass(frozen=True)
class CalibrationFitResult:
    """Result of temperature scaling optimization reducing ECE."""

    temperature: float
    ece_before: float
    ece_after: float
    sample_count: int


@dataclass(frozen=True)
class SafetyRankResult:
    """Batch-invariant fine-ranking result with OOD rejection list and cache provenance."""

    request_id: str
    config_hash: str
    cache_hit: bool
    temperature: float
    ranked_eligible: tuple[RankedCreekScore, ...]
    ood_rejected: tuple[RankedCreekScore, ...]
    pad_masked_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "temperature": self.temperature,
            "eligible_count": len(self.ranked_eligible),
            "ood_rejected_count": len(self.ood_rejected),
            "pad_masked_count": self.pad_masked_count,
            "ranked_eligible": [item.to_dict() for item in self.ranked_eligible],
            "ood_rejected": [item.to_dict() for item in self.ood_rejected],
        }
