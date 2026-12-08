"""Explicit data contracts for paddler context and tide-creek candidate intake."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

SKILL_TIERS: dict[str, int] = {
    "beginner": 1,
    "intermediate": 2,
    "advanced": 3,
}

CANOPY_TYPES: tuple[str, ...] = (
    "rhizophora_arch",
    "avicennia_open",
    "kandelia_tunnel",
    "bruguiera_lagoon",
)

MIN_BOARD_FT = 7.5
MAX_BOARD_FT = 16.0


def parse_utc_epoch(iso_ts: str) -> float:
    """Parse ISO-8601 timestamp (Z or explicit offset) into UTC epoch seconds."""
    if not isinstance(iso_ts, str) or not iso_ts.strip():
        raise ValueError("INVALID_TIMESTAMP_EMPTY")
    normalized = iso_ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def epoch_to_utc_iso(epoch_s: float) -> str:
    """Format UTC epoch seconds as canonical ISO-8601 string with trailing Z."""
    dt = datetime.fromtimestamp(epoch_s, tz=timezone.utc).replace(microsecond=0)
    return dt.isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class PaddlerContext:
    """Validated SUP paddler leader profile and trip timing envelope."""

    leader_id: str
    skill_level: str
    board_length_ft: float
    group_size: int
    departure_utc: str
    departure_epoch_s: float
    trip_duration_minutes: int
    trip_end_epoch_s: float
    preferred_canopies: tuple[str, ...] = ()

    @property
    def skill_rank(self) -> int:
        return SKILL_TIERS[self.skill_level]


@dataclass(frozen=True)
class CreekCandidate:
    """Validated tide-creek candidate ready for hydrological normalization."""

    creek_id: str
    creek_name: str
    flow_velocity_kts: float
    salinity_psu: float
    depth_m: float
    wind_shear_kts: float
    canopy_type: str
    channel_width_m: float
    min_board_ft: float
    max_board_ft: float
    skill_floor: str
    base_relevance_logit: float
    telemetry_updated_utc: str
    telemetry_epoch_s: float
    exposure_rank: int
    board_fit_bonus: float
    skill_headroom: int
    is_pad: bool = False
    # Provenance for unit-canonical flow velocity: raw reading, its declared unit and the
    # canonical knots value actually used downstream.
    flow_velocity_raw: float | None = None
    flow_velocity_unit: str = "kts"
    region_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "creek_id": self.creek_id,
            "creek_name": self.creek_name,
            "flow_velocity_kts": self.flow_velocity_kts,
            "flow_velocity_raw": self.flow_velocity_raw,
            "flow_velocity_unit": self.flow_velocity_unit,
            "region_id": self.region_id,
            "salinity_psu": self.salinity_psu,
            "depth_m": self.depth_m,
            "wind_shear_kts": self.wind_shear_kts,
            "canopy_type": self.canopy_type,
            "channel_width_m": self.channel_width_m,
            "min_board_ft": self.min_board_ft,
            "max_board_ft": self.max_board_ft,
            "skill_floor": self.skill_floor,
            "base_relevance_logit": self.base_relevance_logit,
            "telemetry_updated_utc": self.telemetry_updated_utc,
            "exposure_rank": self.exposure_rank,
            "board_fit_bonus": self.board_fit_bonus,
            "skill_headroom": self.skill_headroom,
            "is_pad": self.is_pad,
        }


@dataclass(frozen=True)
class QuarantinedCreek:
    """Candidate rejected at intake due to equipment, skill, or telemetry errors."""

    creek_id: str
    reason_codes: tuple[str, ...]
    raw_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "creek_id": self.creek_id,
            "reason_codes": list(self.reason_codes),
            "raw_summary": dict(self.raw_summary),
        }


@dataclass(frozen=True)
class IntakeBatchResult:
    """Output of paddler context & creek intake stage."""

    request_id: str
    paddler: PaddlerContext
    accepted: tuple[CreekCandidate, ...]
    quarantined: tuple[QuarantinedCreek, ...]
    pad_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "paddler": {
                "leader_id": self.paddler.leader_id,
                "skill_level": self.paddler.skill_level,
                "board_length_ft": self.paddler.board_length_ft,
                "group_size": self.paddler.group_size,
                "departure_utc": self.paddler.departure_utc,
                "trip_duration_minutes": self.paddler.trip_duration_minutes,
                "preferred_canopies": list(self.paddler.preferred_canopies),
            },
            "accepted_count": len(self.accepted),
            "quarantined_count": len(self.quarantined),
            "pad_count": self.pad_count,
            "accepted": [item.to_dict() for item in self.accepted],
            "quarantined": [item.to_dict() for item in self.quarantined],
        }
