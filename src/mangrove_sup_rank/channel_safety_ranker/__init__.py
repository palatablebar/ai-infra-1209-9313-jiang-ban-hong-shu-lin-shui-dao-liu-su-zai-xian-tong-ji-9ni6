"""Batch-invariant single-sample fine ranker with shifted Softmax and Helmholtz OOD rejection."""

from __future__ import annotations

from .contracts import (
    DEFAULT_CALIBRATION,
    DEFAULT_WEIGHTS,
    CalibrationFitResult,
    RankedCreekScore,
    SafetyRankResult,
)
from .service import (
    ChannelSafetyCache,
    compute_ece,
    decimal_logsumexp_softmax_oracle,
    fit_temperature_scaling,
    helmholtz_free_energy,
    rank_creek_candidates,
    shifted_logsumexp,
    shifted_softmax,
)

__all__ = [
    "CalibrationFitResult",
    "ChannelSafetyCache",
    "DEFAULT_CALIBRATION",
    "DEFAULT_WEIGHTS",
    "RankedCreekScore",
    "SafetyRankResult",
    "compute_ece",
    "decimal_logsumexp_softmax_oracle",
    "fit_temperature_scaling",
    "helmholtz_free_energy",
    "rank_creek_candidates",
    "shifted_logsumexp",
    "shifted_softmax",
]
