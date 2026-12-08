"""Paddler context and mangrove tide-creek candidate intake subsystem."""

from __future__ import annotations

from .contracts import (
    CANOPY_TYPES,
    SKILL_TIERS,
    CreekCandidate,
    IntakeBatchResult,
    PaddlerContext,
    QuarantinedCreek,
)
from .service import intake_creek_candidates, prepare_paddler_context
from .units import (
    CANONICAL_VELOCITY_UNIT,
    KMH_TO_KTS,
    MS_TO_KTS,
    VelocityUnitError,
    canonicalize_velocity_unit,
    knots_to,
    to_knots,
)

__all__ = [
    "CANONICAL_VELOCITY_UNIT",
    "CANOPY_TYPES",
    "KMH_TO_KTS",
    "MS_TO_KTS",
    "SKILL_TIERS",
    "CreekCandidate",
    "IntakeBatchResult",
    "PaddlerContext",
    "QuarantinedCreek",
    "VelocityUnitError",
    "canonicalize_velocity_unit",
    "intake_creek_candidates",
    "knots_to",
    "prepare_paddler_context",
    "to_knots",
]
