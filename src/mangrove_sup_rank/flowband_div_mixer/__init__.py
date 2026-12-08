"""Flow-band quota conservation and sliding-window canopy diversity mixer."""

from __future__ import annotations

from .contracts import (
    BAND_ORDER,
    DiversifiedCreekItem,
    DiversityMixResult,
    QuotaAllocation,
)
from .service import (
    allocate_largest_remainder_quotas,
    diversify_creek_slate,
    max_consecutive_streak,
)

__all__ = [
    "BAND_ORDER",
    "DiversifiedCreekItem",
    "DiversityMixResult",
    "QuotaAllocation",
    "allocate_largest_remainder_quotas",
    "diversify_creek_slate",
    "max_consecutive_streak",
]
