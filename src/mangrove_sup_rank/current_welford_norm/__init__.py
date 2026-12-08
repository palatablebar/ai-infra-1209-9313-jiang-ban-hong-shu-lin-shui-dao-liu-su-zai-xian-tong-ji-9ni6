"""Welford online hydrological feature normalization subsystem."""

from __future__ import annotations

from .contracts import (
    DEFAULT_EPS,
    FEATURE_KEYS,
    NormalizationBatchReport,
    NormalizedCreekFeatures,
    WelfordAccumulatorState,
)
from .local_trust import (
    FusedStreamingWelford,
    build_local_trust_decision,
    calibrate_candidates_streaming,
    calibrate_readings_streaming,
    calibrate_region_priors,
    calibrate_sharded,
)
from .local_trust_contracts import (
    DEFAULT_MIN_SAMPLES_FULL,
    DEFAULT_MIN_SAMPLES_SHRINK,
    DEFAULT_NARROW_WIDTH_M,
    LocalTrustDecision,
    RegionCalibrationReport,
    StreamCalibrationReport,
    TRUST_FULL,
    TRUST_GATED,
    TRUST_MODES,
    TRUST_SHRINK,
)
from .service import (
    BAND_BOUNDARY_TOLERANCE,
    classify_flow_band,
    decimal_welford_oracle,
    fit_welford_priors,
    normalize_creek_features,
    priors_from_seed_dict,
    welford_one_pass,
)

__all__ = [
    "BAND_BOUNDARY_TOLERANCE",
    "DEFAULT_EPS",
    "DEFAULT_MIN_SAMPLES_FULL",
    "DEFAULT_MIN_SAMPLES_SHRINK",
    "DEFAULT_NARROW_WIDTH_M",
    "FEATURE_KEYS",
    "FusedStreamingWelford",
    "LocalTrustDecision",
    "NormalizationBatchReport",
    "NormalizedCreekFeatures",
    "RegionCalibrationReport",
    "StreamCalibrationReport",
    "TRUST_FULL",
    "TRUST_GATED",
    "TRUST_MODES",
    "TRUST_SHRINK",
    "WelfordAccumulatorState",
    "build_local_trust_decision",
    "calibrate_candidates_streaming",
    "calibrate_readings_streaming",
    "calibrate_region_priors",
    "calibrate_sharded",
    "classify_flow_band",
    "decimal_welford_oracle",
    "fit_welford_priors",
    "normalize_creek_features",
    "priors_from_seed_dict",
    "welford_one_pass",
]
