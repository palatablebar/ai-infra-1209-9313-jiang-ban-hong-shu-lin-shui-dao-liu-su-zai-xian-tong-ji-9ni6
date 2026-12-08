"""Validation and equipment-compatibility intake logic for SUP creek candidates."""

from __future__ import annotations

import math
from typing import Any

from .contracts import (
    CANOPY_TYPES,
    MAX_BOARD_FT,
    MIN_BOARD_FT,
    SKILL_TIERS,
    CreekCandidate,
    IntakeBatchResult,
    PaddlerContext,
    QuarantinedCreek,
    epoch_to_utc_iso,
    parse_utc_epoch,
)
from .units import VelocityUnitError, canonicalize_velocity_unit, to_knots


def _as_finite_float(raw: Any, field_name: str, reasons: list[str]) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        reasons.append(f"NON_NUMERIC_{field_name.upper()}")
        return 0.0
    if not math.isfinite(val):
        reasons.append(f"NON_FINITE_{field_name.upper()}")
        return 0.0
    return val


def prepare_paddler_context(raw_ctx: dict[str, Any]) -> PaddlerContext:
    """Validate paddler skill tier, board length in feet, group size, and UTC trip window."""
    if not isinstance(raw_ctx, dict):
        raise ValueError("PADDLER_CONTEXT_NOT_OBJECT")

    leader_id = str(raw_ctx.get("leader_id", "")).strip()
    if not leader_id:
        raise ValueError("MISSING_LEADER_ID")

    skill_level = str(raw_ctx.get("skill_level", "")).strip().lower()
    if skill_level not in SKILL_TIERS:
        raise ValueError(f"UNSUPPORTED_SKILL_LEVEL:{skill_level}")

    try:
        board_length_ft = float(raw_ctx.get("board_length_ft"))
    except (TypeError, ValueError) as exc:
        raise ValueError("INVALID_BOARD_LENGTH_FT") from exc
    if not math.isfinite(board_length_ft) or board_length_ft < MIN_BOARD_FT or board_length_ft > MAX_BOARD_FT:
        raise ValueError(f"OUT_OF_RANGE_BOARD_LENGTH_FT:{board_length_ft}")

    try:
        group_size = int(raw_ctx.get("group_size", 1))
    except (TypeError, ValueError) as exc:
        raise ValueError("INVALID_GROUP_SIZE") from exc
    if group_size < 1 or group_size > 40:
        raise ValueError(f"OUT_OF_RANGE_GROUP_SIZE:{group_size}")

    try:
        trip_duration_minutes = int(raw_ctx.get("trip_duration_minutes", 60))
    except (TypeError, ValueError) as exc:
        raise ValueError("INVALID_TRIP_DURATION") from exc
    if trip_duration_minutes < 15 or trip_duration_minutes > 480:
        raise ValueError(f"OUT_OF_RANGE_TRIP_DURATION:{trip_duration_minutes}")

    dep_raw = str(raw_ctx.get("departure_utc", "")).strip()
    dep_epoch = parse_utc_epoch(dep_raw)
    dep_canonical = epoch_to_utc_iso(dep_epoch)
    trip_end_epoch = dep_epoch + trip_duration_minutes * 60.0

    raw_pref = raw_ctx.get("preferred_canopies") or []
    preferred = tuple(str(c).strip() for c in raw_pref if str(c).strip() in CANOPY_TYPES)

    return PaddlerContext(
        leader_id=leader_id,
        skill_level=skill_level,
        board_length_ft=board_length_ft,
        group_size=group_size,
        departure_utc=dep_canonical,
        departure_epoch_s=dep_epoch,
        trip_duration_minutes=trip_duration_minutes,
        trip_end_epoch_s=trip_end_epoch,
        preferred_canopies=preferred,
    )


def _build_pad_candidate(idx: int, raw: dict[str, Any]) -> CreekCandidate:
    creek_id = str(raw.get("creek_id") or f"__PAD_{idx}__")
    return CreekCandidate(
        creek_id=creek_id,
        creek_name="PAD_SLOT",
        flow_velocity_kts=0.0,
        salinity_psu=0.0,
        depth_m=0.0,
        wind_shear_kts=0.0,
        canopy_type="rhizophora_arch",
        channel_width_m=0.0,
        min_board_ft=MIN_BOARD_FT,
        max_board_ft=MAX_BOARD_FT,
        skill_floor="beginner",
        base_relevance_logit=-1e9,
        telemetry_updated_utc="1970-01-01T00:00:00Z",
        telemetry_epoch_s=0.0,
        exposure_rank=999999,
        board_fit_bonus=0.0,
        skill_headroom=0,
        is_pad=True,
    )


def _resolve_flow_velocity(raw: dict[str, Any], reasons: list[str]) -> tuple[float, float | None, str]:
    """Resolve a current-speed reading in any supported unit into canonical knots.

    Accepts either the legacy ``flow_velocity_kts`` field or the unit-explicit
    ``flow_velocity`` / ``flow_velocity_value`` pair with ``flow_velocity_unit``. The same
    physical reading therefore normalizes to identical knots (and flow band) regardless of
    the unit the buoy used to report it.
    """
    explicit_value = raw.get("flow_velocity", raw.get("flow_velocity_value"))
    if explicit_value is not None:
        raw_value = _as_finite_float(explicit_value, "flow_velocity", reasons)
        try:
            unit = canonicalize_velocity_unit(raw.get("flow_velocity_unit"))
        except VelocityUnitError as exc:
            reasons.append(str(exc))
            unit = "kts"
        try:
            return to_knots(raw_value, unit), raw_value, unit
        except VelocityUnitError:
            reasons.append("NON_FINITE_FLOW_VELOCITY")
            return raw_value, raw_value, unit

    # Legacy/default path: value already expressed in knots.
    kts_value = _as_finite_float(raw.get("flow_velocity_kts"), "flow_velocity_kts", reasons)
    return kts_value, kts_value, "kts"


def intake_creek_candidates(raw_payload: dict[str, Any]) -> IntakeBatchResult:
    """Validate and filter candidate mangrove creeks against paddler board & skill constraints."""
    if not isinstance(raw_payload, dict):
        raise ValueError("PAYLOAD_NOT_OBJECT")

    request_id = str(raw_payload.get("request_id", "REQ-SUP-ANON")).strip() or "REQ-SUP-ANON"
    paddler = prepare_paddler_context(raw_payload.get("paddler_context", {}))

    raw_candidates = raw_payload.get("candidates")
    if not isinstance(raw_candidates, list):
        raise ValueError("CANDIDATES_NOT_LIST")

    accepted: list[CreekCandidate] = []
    quarantined: list[QuarantinedCreek] = []
    seen_ids: set[str] = set()
    pad_count = 0

    for idx, raw in enumerate(raw_candidates):
        if not isinstance(raw, dict):
            quarantined.append(
                QuarantinedCreek(
                    creek_id=f"ROW_{idx}",
                    reason_codes=("CANDIDATE_NOT_OBJECT",),
                    raw_summary={},
                )
            )
            continue

        if bool(raw.get("is_pad", False)):
            pad_count += 1
            accepted.append(_build_pad_candidate(idx, raw))
            continue

        reasons: list[str] = []
        creek_id = str(raw.get("creek_id", "")).strip()
        creek_name = str(raw.get("creek_name", creek_id)).strip() or creek_id
        if not creek_id:
            reasons.append("MISSING_CREEK_ID")
            creek_id = f"UNNAMED_{idx}"
        elif creek_id in seen_ids:
            reasons.append("DUPLICATE_CREEK_ID")
        seen_ids.add(creek_id)

        flow_kts, flow_raw, flow_unit = _resolve_flow_velocity(raw, reasons)
        salinity_psu = _as_finite_float(raw.get("salinity_psu"), "salinity_psu", reasons)
        depth_m = _as_finite_float(raw.get("depth_m"), "depth_m", reasons)
        wind_shear_kts = _as_finite_float(raw.get("wind_shear_kts", 0.0), "wind_shear_kts", reasons)
        channel_width_m = _as_finite_float(raw.get("channel_width_m", 10.0), "channel_width_m", reasons)
        min_board_ft = _as_finite_float(raw.get("min_board_ft", MIN_BOARD_FT), "min_board_ft", reasons)
        max_board_ft = _as_finite_float(raw.get("max_board_ft", MAX_BOARD_FT), "max_board_ft", reasons)
        base_logit = _as_finite_float(raw.get("base_relevance_logit", 0.0), "base_relevance_logit", reasons)

        if flow_kts < 0.0:
            reasons.append("NEGATIVE_FLOW_VELOCITY")
        if salinity_psu < 0.0:
            reasons.append("NEGATIVE_SALINITY")
        if depth_m <= 0.0:
            reasons.append("NON_POSITIVE_DEPTH")
        if wind_shear_kts < 0.0:
            reasons.append("NEGATIVE_WIND_SHEAR")
        if channel_width_m <= 0.0:
            reasons.append("NON_POSITIVE_CHANNEL_WIDTH")
        if min_board_ft > max_board_ft:
            reasons.append("INVALID_BOARD_RANGE")

        canopy_type = str(raw.get("canopy_type", "")).strip()
        if canopy_type not in CANOPY_TYPES:
            reasons.append("UNKNOWN_CANOPY_TYPE")

        skill_floor = str(raw.get("skill_floor", "")).strip().lower()
        if skill_floor not in SKILL_TIERS:
            reasons.append("UNKNOWN_SKILL_FLOOR")
        elif paddler.skill_rank < SKILL_TIERS[skill_floor]:
            reasons.append("SKILL_FLOOR_EXCEEDED")

        if paddler.board_length_ft < min_board_ft or paddler.board_length_ft > max_board_ft:
            reasons.append("BOARD_LENGTH_MISMATCH")

        if channel_width_m < 4.5 and paddler.group_size > 8:
            reasons.append("CHANNEL_TOO_NARROW_FOR_GROUP")

        telemetry_raw = str(raw.get("telemetry_updated_utc", "")).strip()
        telemetry_epoch = 0.0
        telemetry_iso = telemetry_raw
        try:
            telemetry_epoch = parse_utc_epoch(telemetry_raw)
            telemetry_iso = epoch_to_utc_iso(telemetry_epoch)
        except ValueError:
            reasons.append("INVALID_TELEMETRY_TIMESTAMP")

        try:
            exposure_rank = int(raw.get("exposure_rank", idx + 1))
        except (TypeError, ValueError):
            exposure_rank = idx + 1
            reasons.append("INVALID_EXPOSURE_RANK")

        if reasons:
            quarantined.append(
                QuarantinedCreek(
                    creek_id=creek_id,
                    reason_codes=tuple(dict.fromkeys(reasons)),
                    raw_summary={
                        "flow_velocity_kts": raw.get("flow_velocity_kts"),
                        "board_length_ft": paddler.board_length_ft,
                        "min_board_ft": raw.get("min_board_ft"),
                        "max_board_ft": raw.get("max_board_ft"),
                        "skill_floor": skill_floor,
                    },
                )
            )
            continue

        span = max(0.5, max_board_ft - min_board_ft)
        midpoint = 0.5 * (min_board_ft + max_board_ft)
        board_fit_bonus = max(0.0, 1.0 - abs(paddler.board_length_ft - midpoint) / (0.5 * span + 0.5))
        skill_headroom = paddler.skill_rank - SKILL_TIERS[skill_floor]

        accepted.append(
            CreekCandidate(
                creek_id=creek_id,
                creek_name=creek_name,
                flow_velocity_kts=flow_kts,
                salinity_psu=salinity_psu,
                depth_m=depth_m,
                wind_shear_kts=wind_shear_kts,
                canopy_type=canopy_type,
                channel_width_m=channel_width_m,
                min_board_ft=min_board_ft,
                max_board_ft=max_board_ft,
                skill_floor=skill_floor,
                base_relevance_logit=base_logit,
                telemetry_updated_utc=telemetry_iso,
                telemetry_epoch_s=telemetry_epoch,
                exposure_rank=max(1, exposure_rank),
                board_fit_bonus=round(board_fit_bonus, 6),
                skill_headroom=skill_headroom,
                is_pad=False,
                flow_velocity_raw=flow_raw,
                flow_velocity_unit=flow_unit,
                region_id=str(raw.get("region_id", "")).strip(),
            )
        )

    return IntakeBatchResult(
        request_id=request_id,
        paddler=paddler,
        accepted=tuple(accepted),
        quarantined=tuple(quarantined),
        pad_count=pad_count,
    )
