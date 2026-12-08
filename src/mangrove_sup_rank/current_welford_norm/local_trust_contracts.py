"""Contracts for streaming fused calibration and local-vs-global prior trust gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Trust modes for local-creek hydrological readings.
TRUST_GATED = "gated"            # too few local readings: global-region baseline retained
TRUST_SHRINK = "shrink"          # partial evidence: empirical-Bayes shrinkage blend
TRUST_FULL = "full"              # enough local evidence: local statistics fully adopted

TRUST_MODES: tuple[str, ...] = (TRUST_GATED, TRUST_SHRINK, TRUST_FULL)

# Default effective-sample-size thresholds (overridable via policy).
DEFAULT_MIN_SAMPLES_SHRINK = 8
DEFAULT_MIN_SAMPLES_FULL = 30
DEFAULT_NARROW_WIDTH_M = 4.5
DEFAULT_SWIFT_KTS = 3.0


@dataclass(frozen=True)
class LocalTrustDecision:
    """Auditable decision describing how much a region's local readings were trusted.

    The decision is made by the system (not the caller) from the effective local sample
    size, and every field is exported into the ranking journal so the basis of adoption is
    traceable in the final route plan.
    """

    region_id: str
    feature_name: str
    trust_mode: str
    local_count: int
    global_count: int
    local_weight: float
    global_weight: float
    blended_mean: float
    blended_variance: float
    local_mean: float
    local_sample_variance: float
    global_mean: float
    global_variance: float
    narrow_creek: bool
    swift_signal_detected: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "feature_name": self.feature_name,
            "trust_mode": self.trust_mode,
            "local_count": self.local_count,
            "global_count": self.global_count,
            "local_weight": round(self.local_weight, 6),
            "global_weight": round(self.global_weight, 6),
            "blended_mean": round(self.blended_mean, 8),
            "blended_variance": round(self.blended_variance, 8),
            "local_mean": round(self.local_mean, 8),
            "local_sample_variance": round(self.local_sample_variance, 8),
            "global_mean": round(self.global_mean, 8),
            "global_variance": round(self.global_variance, 8),
            "narrow_creek": self.narrow_creek,
            "swift_signal_detected": self.swift_signal_detected,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class RegionCalibrationReport:
    """Per-region blended priors plus the trust evidence backing each blend."""

    region_id: str
    local_count: int
    narrow_creek: bool
    feature_states: dict[str, Any]
    trust_decisions: tuple[LocalTrustDecision, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "local_count": self.local_count,
            "narrow_creek": self.narrow_creek,
            "trust_decisions": [d.to_dict() for d in self.trust_decisions],
        }


@dataclass
class StreamCalibrationReport:
    """Result of the fused one-pass streaming calibration over a reading batch."""

    total_readings: int
    feature_names: tuple[str, ...]
    feature_states: dict[str, Any]
    peak_extra_state_bytes: int
    batches_merged: int = field(default=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_readings": self.total_readings,
            "feature_names": list(self.feature_names),
            "feature_states": {k: v.to_dict() for k, v in self.feature_states.items()},
            "peak_extra_state_bytes": self.peak_extra_state_bytes,
            "batches_merged": self.batches_merged,
        }
