"""Contracts for half-open UTC tidal hazard windows and freshness decay reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TideHazardWindow:
    """UTC half-open [start_epoch_s, end_epoch_s) surge-backflow hazard window."""

    window_id: str
    creek_id: str
    start_utc: str
    end_utc: str
    start_epoch_s: float
    end_epoch_s: float
    hazard_type: str
    peak_backflow_kts: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "creek_id": self.creek_id,
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "hazard_type": self.hazard_type,
            "peak_backflow_kts": self.peak_backflow_kts,
        }


@dataclass(frozen=True)
class ExcludedHazardItem:
    """Creek excluded during floodtide rerank due to active hazard window or stale buoy."""

    creek_id: str
    creek_name: str
    reason_code: str
    window_id: str | None
    telemetry_age_minutes: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "creek_id": self.creek_id,
            "creek_name": self.creek_name,
            "reason_code": self.reason_code,
            "window_id": self.window_id,
            "telemetry_age_minutes": round(self.telemetry_age_minutes, 3),
        }


@dataclass(frozen=True)
class FinalCreekSlateItem:
    """Final ranked creek item after tidal window filtering and freshness decay."""

    final_rank: int
    creek_id: str
    creek_name: str
    flow_band: str
    canopy_type: str
    diversified_score: float
    freshness_decay: float
    final_rerank_score: float
    telemetry_age_minutes: float
    calibrated_prob: float
    exposure_rank: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_rank": self.final_rank,
            "creek_id": self.creek_id,
            "creek_name": self.creek_name,
            "flow_band": self.flow_band,
            "canopy_type": self.canopy_type,
            "diversified_score": round(self.diversified_score, 6),
            "freshness_decay": round(self.freshness_decay, 6),
            "final_rerank_score": round(self.final_rerank_score, 6),
            "telemetry_age_minutes": round(self.telemetry_age_minutes, 3),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "exposure_rank": self.exposure_rank,
        }


@dataclass(frozen=True)
class FloodtideRerankResult:
    """Final reranked creek slate with half-open hazard exclusions and cache status."""

    request_id: str
    config_hash: str
    cache_hit: bool
    departure_utc: str
    trip_end_utc: str
    final_slate: tuple[FinalCreekSlateItem, ...]
    excluded: tuple[ExcludedHazardItem, ...]
    max_flow_band_streak: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "departure_utc": self.departure_utc,
            "trip_end_utc": self.trip_end_utc,
            "final_count": len(self.final_slate),
            "excluded_count": len(self.excluded),
            "max_flow_band_streak": self.max_flow_band_streak,
            "final_slate": [item.to_dict() for item in self.final_slate],
            "excluded": [item.to_dict() for item in self.excluded],
        }
