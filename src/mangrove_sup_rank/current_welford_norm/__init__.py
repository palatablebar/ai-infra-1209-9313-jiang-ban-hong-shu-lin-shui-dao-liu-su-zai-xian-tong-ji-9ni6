"""Welford online hydrological feature normalization subsystem."""

from __future__ import annotations

from .contracts import (
    DEFAULT_EPS,
    FEATURE_KEYS,
    NormalizationBatchReport,
    NormalizedCreekFeatures,
    WelfordAccumulatorState,
)
from .service import (
    classify_flow_band,
    decimal_welford_oracle,
    fit_welford_priors,
    normalize_creek_features,
)

__all__ = [
    "DEFAULT_EPS",
    "FEATURE_KEYS",
    "NormalizationBatchReport",
    "NormalizedCreekFeatures",
    "WelfordAccumulatorState",
    "classify_flow_band",
    "decimal_welford_oracle",
    "fit_welford_priors",
    "normalize_creek_features",
]
