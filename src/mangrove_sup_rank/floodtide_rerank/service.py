"""Half-open [start, end) floodtide hazard exclusion and exponential freshness reranking."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Sequence

from mangrove_sup_rank.flowband_div_mixer.contracts import DiversifiedCreekItem, DiversityMixResult

from .contracts import (
    ExcludedHazardItem,
    FinalCreekSlateItem,
    FloodtideRerankResult,
    TideHazardWindow,
)


def _parse_utc(ts: str) -> float:
    norm = ts.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def _epoch_to_iso(epoch_s: float) -> str:
    return (
        datetime.fromtimestamp(epoch_s, tz=timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def half_open_contains(ts_epoch_s: float, start_epoch_s: float, end_epoch_s: float) -> bool:
    """Return True iff ts_epoch_s lies in the half-open interval [start_epoch_s, end_epoch_s)."""
    return start_epoch_s <= ts_epoch_s < end_epoch_s


def half_open_overlaps(
    a_start: float,
    a_end: float,
    b_start: float,
    b_end: float,
) -> bool:
    """Return True iff half-open intervals [a_start, a_end) and [b_start, b_end) intersect."""
    if a_end <= a_start or b_end <= b_start:
        return False
    return a_start < b_end and b_start < a_end


def parse_hazard_windows(raw_windows: Sequence[dict[str, Any]]) -> list[TideHazardWindow]:
    """Parse and validate UTC half-open [start, end) floodtide hazard windows."""
    windows: list[TideHazardWindow] = []
    for raw in raw_windows:
        start_s = _parse_utc(str(raw["start_utc"]))
        end_s = _parse_utc(str(raw["end_utc"]))
        if end_s <= start_s:
            raise ValueError(f"INVALID_HALF_OPEN_WINDOW:{raw.get('window_id', raw.get('creek_id'))}")
        windows.append(
            TideHazardWindow(
                window_id=str(raw.get("window_id", "HW-UNNAMED")),
                creek_id=str(raw["creek_id"]),
                start_utc=_epoch_to_iso(start_s),
                end_utc=_epoch_to_iso(end_s),
                start_epoch_s=start_s,
                end_epoch_s=end_s,
                hazard_type=str(raw.get("hazard_type", "flood_bore_backflow")),
                peak_backflow_kts=float(raw.get("peak_backflow_kts", 3.5)),
            )
        )
    return windows


def check_adjacent_windows_disjoint(windows: Sequence[TideHazardWindow]) -> tuple[bool, list[tuple[str, str]]]:
    """Verify per-creek half-open windows have no interior overlap (touching endpoints allowed)."""
    by_creek: dict[str, list[TideHazardWindow]] = {}
    for w in windows:
        by_creek.setdefault(w.creek_id, []).append(w)
    collisions: list[tuple[str, str]] = []
    for _, creek_wins in by_creek.items():
        ordered = sorted(creek_wins, key=lambda x: (x.start_epoch_s, x.end_epoch_s))
        for prev, cur in zip(ordered, ordered[1:]):
            if half_open_overlaps(prev.start_epoch_s, prev.end_epoch_s, cur.start_epoch_s, cur.end_epoch_s):
                collisions.append((prev.window_id, cur.window_id))
    return (len(collisions) == 0), collisions


class FloodtideRerankCache:
    """Stage cache keyed by (code_version, config_hash, departure_epoch, candidates)."""

    def __init__(self, code_version: str = "mangrove_sup_rank-0.1.0") -> None:
        self.code_version = code_version
        self._entries: dict[str, FloodtideRerankResult] = {}

    def build_key(
        self,
        config_hash: str,
        mix_result: DiversityMixResult,
        departure_epoch_s: float,
        trip_end_epoch_s: float,
    ) -> str:
        sig = json.dumps(
            {
                "code_version": self.code_version,
                "config_hash": config_hash,
                "request_id": mix_result.request_id,
                "departure": departure_epoch_s,
                "trip_end": trip_end_epoch_s,
                "creeks": [item.creek_id for item in mix_result.slated] + [item.creek_id for item in mix_result.overflow],
            },
            sort_keys=True,
        )
        return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]

    def get(self, key: str) -> FloodtideRerankResult | None:
        return self._entries.get(key)

    def put(self, key: str, result: FloodtideRerankResult) -> None:
        self._entries[key] = result

    def invalidate_except(self, active_config_hash: str) -> int:
        stale = [k for k, v in self._entries.items() if v.config_hash != active_config_hash]
        for k in stale:
            del self._entries[k]
        return len(stale)


def _compute_freshness_decay(age_minutes: float, half_life_minutes: float) -> float:
    clamped_age = max(0.0, age_minutes)
    hl = max(1.0, half_life_minutes)
    return 0.5 ** (clamped_age / hl)


def _max_band_streak(items: Sequence[FinalCreekSlateItem]) -> int:
    if not items:
        return 0
    best = 1
    cur = 1
    for prev, nxt in zip(items, items[1:]):
        if nxt.flow_band == prev.flow_band:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best


def rerank_for_floodtide(
    mix_result: DiversityMixResult,
    policy_payload: dict[str, Any],
    departure_epoch_s: float,
    trip_end_epoch_s: float,
    config_hash: str,
    cache: FloodtideRerankCache | None = None,
) -> FloodtideRerankResult:
    """Filter out half-open floodtide hazard windows and stale telemetry, then rerank."""
    if cache is not None:
        cache_key = cache.build_key(config_hash, mix_result, departure_epoch_s, trip_end_epoch_s)
        cached = cache.get(cache_key)
        if cached is not None and cached.config_hash == config_hash:
            return FloodtideRerankResult(
                request_id=cached.request_id,
                config_hash=cached.config_hash,
                cache_hit=True,
                departure_utc=cached.departure_utc,
                trip_end_utc=cached.trip_end_utc,
                final_slate=cached.final_slate,
                excluded=cached.excluded,
                max_flow_band_streak=cached.max_flow_band_streak,
            )

    ft_cfg = policy_payload.get("floodtide_rerank") or {}
    half_life = float(ft_cfg.get("freshness_half_life_minutes", 90.0))
    max_age = float(ft_cfg.get("max_telemetry_age_minutes", 360.0))
    slate_size = int(policy_payload.get("slate_size", 6))

    windows = parse_hazard_windows(policy_payload.get("hazard_windows") or [])
    windows_by_creek: dict[str, list[TideHazardWindow]] = {}
    for w in windows:
        windows_by_creek.setdefault(w.creek_id, []).append(w)

    all_candidates: list[DiversifiedCreekItem] = list(mix_result.slated) + list(mix_result.overflow)
    surviving: list[tuple[DiversifiedCreekItem, float, float, float]] = []
    excluded: list[ExcludedHazardItem] = []

    for item in all_candidates:
        age_minutes = max(0.0, (departure_epoch_s - item.telemetry_epoch_s) / 60.0)
        if age_minutes > max_age:
            excluded.append(
                ExcludedHazardItem(
                    creek_id=item.creek_id,
                    creek_name=item.creek_name,
                    reason_code="STALE_BUOY_TELEMETRY",
                    window_id=None,
                    telemetry_age_minutes=age_minutes,
                )
            )
            continue

        matched_window: TideHazardWindow | None = None
        for w in windows_by_creek.get(item.creek_id, ()):
            if half_open_contains(departure_epoch_s, w.start_epoch_s, w.end_epoch_s) or half_open_overlaps(
                departure_epoch_s, trip_end_epoch_s, w.start_epoch_s, w.end_epoch_s
            ):
                matched_window = w
                break

        if matched_window is not None:
            excluded.append(
                ExcludedHazardItem(
                    creek_id=item.creek_id,
                    creek_name=item.creek_name,
                    reason_code="FLOOD_SURGE_ACTIVE",
                    window_id=matched_window.window_id,
                    telemetry_age_minutes=age_minutes,
                )
            )
            continue

        decay = _compute_freshness_decay(age_minutes, half_life)
        # Preserve diversity-scatter priority while tilting by hydrological freshness
        rerank_score = item.diversified_score + 0.35 * decay - 0.02 * (item.position - 1)
        surviving.append((item, decay, rerank_score, age_minutes))

    # Re-interleave surviving items to avoid adjacent flow-band streaks after exclusions
    remaining = sorted(surviving, key=lambda row: (-row[2], row[0].creek_id))
    ordered: list[tuple[DiversifiedCreekItem, float, float, float]] = []
    limit = min(slate_size, len(remaining))
    while len(ordered) < limit and remaining:
        last_band = ordered[-1][0].flow_band if ordered else None
        pick_idx = 0
        if last_band is not None:
            for idx, row in enumerate(remaining):
                if row[0].flow_band != last_band:
                    pick_idx = idx
                    break
        ordered.append(remaining.pop(pick_idx))

    final_items = tuple(
        FinalCreekSlateItem(
            final_rank=rank,
            creek_id=item.creek_id,
            creek_name=item.creek_name,
            flow_band=item.flow_band,
            canopy_type=item.canopy_type,
            diversified_score=item.diversified_score,
            freshness_decay=decay,
            final_rerank_score=score,
            telemetry_age_minutes=age_m,
            calibrated_prob=item.calibrated_prob,
            exposure_rank=item.exposure_rank,
        )
        for rank, (item, decay, score, age_m) in enumerate(ordered, start=1)
    )

    result = FloodtideRerankResult(
        request_id=mix_result.request_id,
        config_hash=config_hash,
        cache_hit=False,
        departure_utc=_epoch_to_iso(departure_epoch_s),
        trip_end_utc=_epoch_to_iso(trip_end_epoch_s),
        final_slate=final_items,
        excluded=tuple(excluded),
        max_flow_band_streak=_max_band_streak(final_items),
    )
    if cache is not None:
        cache.put(cache.build_key(config_hash, mix_result, departure_epoch_s, trip_end_epoch_s), result)
    return result
