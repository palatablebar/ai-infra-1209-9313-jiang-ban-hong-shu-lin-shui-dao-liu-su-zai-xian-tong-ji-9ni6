"""Largest-remainder flow-band quota allocator and sliding-window diversity scatter."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Any, Sequence

from mangrove_sup_rank.channel_safety_ranker.contracts import RankedCreekScore, SafetyRankResult

from .contracts import (
    BAND_ORDER,
    DiversifiedCreekItem,
    DiversityMixResult,
    QuotaAllocation,
)


def allocate_largest_remainder_quotas(
    slate_size: int,
    band_shares: dict[str, float],
) -> QuotaAllocation:
    """Allocate integer flow-band quotas summing strictly to slate_size via Hamilton method."""
    if slate_size < 0:
        raise ValueError(f"SLATE_SIZE_NEGATIVE:{slate_size}")
    if not band_shares:
        raise ValueError("EMPTY_BAND_SHARES")

    ordered_bands = [b for b in BAND_ORDER if b in band_shares] + sorted(
        b for b in band_shares if b not in BAND_ORDER
    )

    ctx = getcontext()
    prev_prec = ctx.prec
    ctx.prec = 28
    try:
        dec_shares = {b: Decimal(str(float(band_shares[b]))) for b in ordered_bands}
        if any(v < Decimal("0") for v in dec_shares.values()):
            raise ValueError("NEGATIVE_BAND_SHARE")
        total_share = sum(dec_shares.values(), Decimal("0"))
        if total_share <= Decimal("0"):
            raise ValueError("ZERO_TOTAL_BAND_SHARE")

        norm_shares = {b: dec_shares[b] / total_share for b in ordered_bands}
        exact_targets = {b: Decimal(slate_size) * norm_shares[b] for b in ordered_bands}
        floors = {b: int(exact_targets[b]) for b in ordered_bands}
        remainders = {b: exact_targets[b] - Decimal(floors[b]) for b in ordered_bands}

        deficit = slate_size - sum(floors.values())
        band_rank = {b: idx for idx, b in enumerate(ordered_bands)}
        priority = sorted(
            ordered_bands,
            key=lambda b: (-remainders[b], band_rank[b], b),
        )
        allocated = dict(floors)
        for idx in range(deficit):
            chosen_band = priority[idx % len(priority)]
            allocated[chosen_band] += 1
    finally:
        ctx.prec = prev_prec

    total_allocated = sum(allocated.values())
    if total_allocated != slate_size:
        raise AssertionError(f"QUOTA_CONSERVATION_VIOLATED:{total_allocated}!={slate_size}")

    return QuotaAllocation(
        slate_size=slate_size,
        raw_shares={b: float(band_shares[b]) for b in ordered_bands},
        allocated_counts=allocated,
        total_allocated=total_allocated,
        conservation_verified=True,
    )


def max_consecutive_streak(labels: Sequence[str]) -> int:
    """Return maximum run length of identical adjacent labels."""
    if not labels:
        return 0
    best = 1
    current = 1
    for prev, cur in zip(labels, labels[1:]):
        if cur == prev:
            current += 1
            if current > best:
                best = current
        else:
            current = 1
    return best


def _would_exceed_streak(chosen_labels: Sequence[str], candidate_label: str, max_streak: int) -> bool:
    if max_streak <= 0:
        return False
    if len(chosen_labels) < max_streak:
        return False
    tail = chosen_labels[-max_streak:]
    return all(item == candidate_label for item in tail)


def _select_next_candidate(
    pool: list[RankedCreekScore],
    chosen_bands: list[str],
    chosen_canopies: list[str],
    remaining_quota: dict[str, int],
    max_flow_streak: int,
    max_canopy_streak: int,
    scatter_window: int,
) -> tuple[int, float]:
    """Select next candidate index and diversity penalty under hierarchical constraints."""
    recent_bands = chosen_bands[-max(1, scatter_window - 1):] if scatter_window > 1 else []
    recent_canopies = chosen_canopies[-max(1, scatter_window - 1):] if scatter_window > 1 else []

    tiers: tuple[tuple[bool, bool, bool], ...] = (
        (True, True, True),
        (True, True, False),
        (True, False, False),
        (False, True, False),
        (False, False, False),
    )

    for require_quota, enforce_flow, enforce_canopy in tiers:
        best_idx: int | None = None
        best_key: tuple[float, float, str] | None = None
        best_penalty = 0.0
        for idx, item in enumerate(pool):
            if require_quota and remaining_quota.get(item.flow_band, 0) <= 0:
                continue
            if enforce_flow and _would_exceed_streak(chosen_bands, item.flow_band, max_flow_streak):
                continue
            if enforce_canopy and _would_exceed_streak(chosen_canopies, item.canopy_type, max_canopy_streak):
                continue

            band_repeats = sum(1 for b in recent_bands if b == item.flow_band)
            canopy_repeats = sum(1 for c in recent_canopies if c == item.canopy_type)
            penalty = 0.12 * band_repeats + 0.08 * canopy_repeats
            effective = item.safety_score - penalty
            rank_key = (-effective, -item.safety_score, item.creek_id)
            if best_key is None or rank_key < best_key:
                best_key = rank_key
                best_idx = idx
                best_penalty = penalty
        if best_idx is not None:
            return best_idx, best_penalty

    return 0, 0.0


def diversify_creek_slate(
    safety_result: SafetyRankResult,
    policy_payload: dict[str, Any],
) -> DiversityMixResult:
    """Apply largest-remainder flow-band quotas and sliding-window canopy scatter."""
    slate_size = int(policy_payload.get("slate_size", 6))
    band_shares = policy_payload.get("flow_band_quotas") or {
        "slack": 0.25,
        "moderate": 0.40,
        "brisk": 0.25,
        "swift": 0.10,
    }
    div_cfg = policy_payload.get("diversity_limits") or {}
    max_flow_streak = int(div_cfg.get("max_consecutive_flow_band", 1))
    max_canopy_streak = int(div_cfg.get("max_consecutive_canopy", 2))
    scatter_window = int(div_cfg.get("scatter_window", 3))

    eligible = list(safety_result.ranked_eligible)
    effective_target = min(slate_size, len(eligible))
    quota_plan = allocate_largest_remainder_quotas(slate_size, band_shares)

    # Reconcile target quotas when total eligible < slate_size while keeping base plan exact.
    if effective_target < slate_size:
        working_plan = allocate_largest_remainder_quotas(effective_target, band_shares)
        remaining_quota = dict(working_plan.allocated_counts)
    else:
        remaining_quota = dict(quota_plan.allocated_counts)

    pool = sorted(eligible, key=lambda x: (-x.safety_score, -x.calibrated_prob, x.creek_id))
    slated: list[DiversifiedCreekItem] = []
    chosen_bands: list[str] = []
    chosen_canopies: list[str] = []

    for pos in range(1, effective_target + 1):
        idx, penalty = _select_next_candidate(
            pool=pool,
            chosen_bands=chosen_bands,
            chosen_canopies=chosen_canopies,
            remaining_quota=remaining_quota,
            max_flow_streak=max_flow_streak,
            max_canopy_streak=max_canopy_streak,
            scatter_window=scatter_window,
        )
        chosen = pool.pop(idx)
        chosen_bands.append(chosen.flow_band)
        chosen_canopies.append(chosen.canopy_type)
        if remaining_quota.get(chosen.flow_band, 0) > 0:
            remaining_quota[chosen.flow_band] -= 1
        slated.append(
            DiversifiedCreekItem(
                position=pos,
                creek_id=chosen.creek_id,
                creek_name=chosen.creek_name,
                flow_band=chosen.flow_band,
                canopy_type=chosen.canopy_type,
                safety_score=chosen.safety_score,
                calibrated_prob=chosen.calibrated_prob,
                diversity_penalty=penalty,
                diversified_score=chosen.safety_score - penalty,
                telemetry_epoch_s=chosen.telemetry_epoch_s,
                exposure_rank=chosen.exposure_rank,
            )
        )

    overflow = [
        DiversifiedCreekItem(
            position=effective_target + offset,
            creek_id=item.creek_id,
            creek_name=item.creek_name,
            flow_band=item.flow_band,
            canopy_type=item.canopy_type,
            safety_score=item.safety_score,
            calibrated_prob=item.calibrated_prob,
            diversity_penalty=0.0,
            diversified_score=item.safety_score,
            telemetry_epoch_s=item.telemetry_epoch_s,
            exposure_rank=item.exposure_rank,
        )
        for offset, item in enumerate(pool, start=1)
    ]

    band_dist: dict[str, int] = {}
    for item in slated:
        band_dist[item.flow_band] = band_dist.get(item.flow_band, 0) + 1

    return DiversityMixResult(
        request_id=safety_result.request_id,
        config_hash=safety_result.config_hash,
        quota_plan=quota_plan,
        slated=tuple(slated),
        overflow=tuple(overflow),
        max_flow_band_streak=max_consecutive_streak(chosen_bands),
        max_canopy_streak=max_consecutive_streak(chosen_canopies),
        band_distribution=band_dist,
    )
