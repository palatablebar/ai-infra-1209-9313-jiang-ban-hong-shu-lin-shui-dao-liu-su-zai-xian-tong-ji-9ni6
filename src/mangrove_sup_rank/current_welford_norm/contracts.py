"""Contracts for Welford one-pass hydrological normalization and flow-band tagging."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

DEFAULT_EPS = 1e-8
FEATURE_KEYS: tuple[str, ...] = (
    "flow_velocity_kts",
    "salinity_psu",
    "depth_m",
    "wind_shear_kts",
)


@dataclass(frozen=True)
class WelfordAccumulatorState:
    """Single-pass Welford mean and M2 accumulator state."""

    feature_name: str
    count: int
    mean: float
    m2: float
    eps: float = DEFAULT_EPS

    @property
    def variance(self) -> float:
        if self.count <= 0:
            return 0.0
        return max(0.0, self.m2 / float(self.count))

    @property
    def std(self) -> float:
        return math.sqrt(self.variance + self.eps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "variance": self.variance,
            "std": self.std,
            "eps": self.eps,
        }


@dataclass(frozen=True)
class NormalizedCreekFeatures:
    """Normalized feature vector and flow-band classification for one creek."""

    creek_id: str
    z_flow_velocity: float
    z_salinity: float
    z_depth: float
    z_wind_shear: float
    z_l2_norm: float
    flow_band: str
    is_pad: bool
    used_frozen_prior: bool
    variance_floor_triggered: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "creek_id": self.creek_id,
            "z_flow_velocity": round(self.z_flow_velocity, 6),
            "z_salinity": round(self.z_salinity, 6),
            "z_depth": round(self.z_depth, 6),
            "z_wind_shear": round(self.z_wind_shear, 6),
            "z_l2_norm": round(self.z_l2_norm, 6),
            "flow_band": self.flow_band,
            "is_pad": self.is_pad,
            "used_frozen_prior": self.used_frozen_prior,
            "variance_floor_triggered": self.variance_floor_triggered,
        }


@dataclass(frozen=True)
class NormalizationBatchReport:
    """Normalized creek batch together with Welford state and stability metadata."""

    request_id: str
    normalized: tuple[NormalizedCreekFeatures, ...]
    feature_states: dict[str, WelfordAccumulatorState]
    mode: str
    zero_variance_features: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "mode": self.mode,
            "zero_variance_features": list(self.zero_variance_features),
            "feature_states": {k: v.to_dict() for k, v in self.feature_states.items()},
            "normalized": [item.to_dict() for item in self.normalized],
        }
