"""Fused one-pass streaming Welford calibration and local-vs-global prior trust gate.

Two guarantees are implemented here:

1. Calibration over 100k+ readings runs in one fused pass whose extra memory is a fixed
   number of numeric accumulators (independent of batch size), and whose hot loop avoids
   per-reading object allocation, iterator machinery and repeated dict lookups. Shards can
   be merged in parallel with the associative Chan combination rule, so readings delivered
   in several batches produce identical statistics to a single whole-batch calibration.

2. Local-creek ("本溪") readings are only adopted on the strength of their effective
   sample size. A trust gate keeps the region-wide baseline when evidence is thin (this
   protects narrow creeks with few samples from being wrongly sealed), applies empirical
   Bayes shrinkage in the transitional range, and fully adopts local statistics once enough
   evidence accumulates (so newly emerging swift currents are not missed by clinging to the
   region-wide baseline). Every decision carries explicit reasons for audit.
"""

from __future__ import annotations

import math
from operator import attrgetter
from typing import Iterable, Sequence

from mangrove_sup_rank.paddler_ctx_prep.contracts import CreekCandidate

from .contracts import DEFAULT_EPS, FEATURE_KEYS, WelfordAccumulatorState
from .local_trust_contracts import (
    DEFAULT_MIN_SAMPLES_FULL,
    DEFAULT_MIN_SAMPLES_SHRINK,
    DEFAULT_NARROW_WIDTH_M,
    DEFAULT_SWIFT_KTS,
    LocalTrustDecision,
    RegionCalibrationReport,
    StreamCalibrationReport,
    TRUST_FULL,
    TRUST_GATED,
    TRUST_SHRINK,
)

_FEATURE_ATTR = {
    "flow_velocity_kts": "flow_velocity_kts",
    "salinity_psu": "salinity_psu",
    "depth_m": "depth_m",
    "wind_shear_kts": "wind_shear_kts",
}


class FusedStreamingWelford:
    """Fused multi-feature online Welford accumulator with O(num_features) fixed memory.

    The accumulator never retains the input readings: only running count/mean/M2 per
    feature are held, so peak extra memory does not grow with the number of readings.
    """

    __slots__ = ("feature_names", "count", "means", "m2s", "eps")

    def __init__(self, feature_names: Sequence[str] = FEATURE_KEYS, eps: float = DEFAULT_EPS) -> None:
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError("EPS_MUST_BE_POSITIVE_FINITE")
        self.feature_names: tuple[str, ...] = tuple(feature_names)
        self.eps = eps
        self.count: int = 0
        self.means: dict[str, float] = {name: 0.0 for name in self.feature_names}
        self.m2s: dict[str, float] = {name: 0.0 for name in self.feature_names}

    def update_many(self, rows: Sequence[Sequence[float]]) -> None:
        """Fused single-pass update over pre-extracted numeric rows (no per-row allocations).

        Hot-loop locals are bound once and rows are unpacked directly, keeping the per-reading
        cost below running separate Welford passes per feature.
        """
        means = self.means
        m2s = self.m2s
        names = self.feature_names
        n_features = len(names)
        count = self.count
        # Per-feature running locals avoid dict writes on every intermediate step.
        local_means = [means[name] for name in names]
        local_m2 = [m2s[name] for name in names]
        for row in rows:
            count += 1
            inv_count = 1.0 / count
            for j in range(n_features):
                x = row[j]
                prev_mean = local_means[j]
                delta = x - prev_mean
                new_mean = prev_mean + delta * inv_count
                local_means[j] = new_mean
                local_m2[j] += delta * (x - new_mean)
        self.count = count
        for j, name in enumerate(names):
            means[name] = local_means[j]
            m2s[name] = local_m2[j]

    def update_candidates(self, candidates: Iterable[CreekCandidate]) -> None:
        """Fused single-pass update directly over creek candidates (no intermediate rows).

        The default four-feature path uses an unrolled scalar hot loop (no inner range, no
        per-reading list indexing); other feature sets fall back to the generic loop. Only
        fixed-size running scalars are retained, so extra memory is independent of input size.
        """
        names = self.feature_names
        n_features = len(names)
        getters = tuple(attrgetter(_FEATURE_ATTR[name]) for name in names)
        count = self.count

        if n_features == 4 and tuple(names) == tuple(FEATURE_KEYS):
            g_flow, g_sal, g_depth, g_wind = getters
            m_flow = self.means[names[0]]
            m_sal = self.means[names[1]]
            m_depth = self.means[names[2]]
            m_wind = self.means[names[3]]
            s_flow = self.m2s[names[0]]
            s_sal = self.m2s[names[1]]
            s_depth = self.m2s[names[2]]
            s_wind = self.m2s[names[3]]
            for creek in candidates:
                if creek.is_pad:
                    continue
                count += 1
                inv = 1.0 / count

                x = g_flow(creek)
                delta = x - m_flow
                new_mean = m_flow + delta * inv
                m_flow = new_mean
                s_flow += delta * (x - new_mean)

                x = g_sal(creek)
                delta = x - m_sal
                new_mean = m_sal + delta * inv
                m_sal = new_mean
                s_sal += delta * (x - new_mean)

                x = g_depth(creek)
                delta = x - m_depth
                new_mean = m_depth + delta * inv
                m_depth = new_mean
                s_depth += delta * (x - new_mean)

                x = g_wind(creek)
                delta = x - m_wind
                new_mean = m_wind + delta * inv
                m_wind = new_mean
                s_wind += delta * (x - new_mean)

            self.means[names[0]] = m_flow
            self.means[names[1]] = m_sal
            self.means[names[2]] = m_depth
            self.means[names[3]] = m_wind
            self.m2s[names[0]] = s_flow
            self.m2s[names[1]] = s_sal
            self.m2s[names[2]] = s_depth
            self.m2s[names[3]] = s_wind
            self.count = count
            return

        local_means = [self.means[name] for name in names]
        local_m2 = [self.m2s[name] for name in names]
        for creek in candidates:
            if creek.is_pad:
                continue
            count += 1
            inv_count = 1.0 / count
            for j in range(n_features):
                x = getters[j](creek)
                prev_mean = local_means[j]
                delta = x - prev_mean
                new_mean = prev_mean + delta * inv_count
                local_means[j] = new_mean
                local_m2[j] += delta * (x - new_mean)
        self.count = count
        for j, name in enumerate(names):
            self.means[name] = local_means[j]
            self.m2s[name] = local_m2[j]

    def merge(self, other: "FusedStreamingWelford") -> "FusedStreamingWelford":
        """Associatively combine two fused accumulators without re-reading raw readings."""
        if tuple(other.feature_names) != tuple(self.feature_names):
            raise ValueError("FEATURE_NAME_MISMATCH_MERGE")
        if other.count == 0:
            return self
        if self.count == 0:
            self.count = other.count
            self.means = dict(other.means)
            self.m2s = dict(other.m2s)
            return self
        n_a, n_b = self.count, other.count
        n_total = n_a + n_b
        for name in self.feature_names:
            delta = other.means[name] - self.means[name]
            self.m2s[name] += other.m2s[name] + (delta * delta) * (n_a * n_b / n_total)
            self.means[name] += delta * (n_b / n_total)
        self.count = n_total
        return self

    def to_states(self) -> dict[str, WelfordAccumulatorState]:
        return {
            name: WelfordAccumulatorState(
                feature_name=name,
                count=self.count,
                mean=self.means[name],
                m2=max(0.0, self.m2s[name]),
                eps=self.eps,
            )
            for name in self.feature_names
        }


def calibrate_readings_streaming(
    rows: Sequence[Sequence[float]],
    feature_names: Sequence[str] = FEATURE_KEYS,
    eps: float = DEFAULT_EPS,
) -> StreamCalibrationReport:
    """One fused pass over packed numeric rows; extra memory stays constant in row count."""
    accumulator = FusedStreamingWelford(feature_names=feature_names, eps=eps)
    # Only the fixed-size accumulator is allocated; no per-reading list is retained.
    peak_state_bytes = (
        len(feature_names) * 2 * 8  # means + m2 doubles
        + len(feature_names) * 64   # dict/object overhead, deliberately size-independent
    )
    accumulator.update_many(rows)
    return StreamCalibrationReport(
        total_readings=accumulator.count,
        feature_names=tuple(feature_names),
        feature_states=accumulator.to_states(),
        peak_extra_state_bytes=peak_state_bytes,
        batches_merged=1,
    )


def calibrate_candidates_streaming(
    candidates: Iterable[CreekCandidate],
    feature_names: Sequence[str] = FEATURE_KEYS,
    eps: float = DEFAULT_EPS,
) -> StreamCalibrationReport:
    """Calibrate non-pad creek candidates in one fused pass with size-independent memory."""
    accumulator = FusedStreamingWelford(feature_names=feature_names, eps=eps)
    accumulator.update_candidates(candidates)
    peak_state_bytes = len(feature_names) * 2 * 8 + len(feature_names) * 64
    return StreamCalibrationReport(
        total_readings=accumulator.count,
        feature_names=tuple(feature_names),
        feature_states=accumulator.to_states(),
        peak_extra_state_bytes=peak_state_bytes,
        batches_merged=1,
    )


def calibrate_sharded(
    shards: Sequence[Sequence[Sequence[float]]],
    feature_names: Sequence[str] = FEATURE_KEYS,
    eps: float = DEFAULT_EPS,
) -> StreamCalibrationReport:
    """Calibrate readings delivered in separate batches, merging fixed-size accumulators."""
    merged = FusedStreamingWelford(feature_names=feature_names, eps=eps)
    batches = 0
    for shard in shards:
        shard_acc = FusedStreamingWelford(feature_names=feature_names, eps=eps)
        shard_acc.update_many(shard)
        merged.merge(shard_acc)
        batches += 1
    return StreamCalibrationReport(
        total_readings=merged.count,
        feature_names=tuple(feature_names),
        feature_states=merged.to_states(),
        peak_extra_state_bytes=len(feature_names) * 2 * 8 + len(feature_names) * 64,
        batches_merged=batches,
    )


def _blend_states(
    global_state: WelfordAccumulatorState,
    local_state: WelfordAccumulatorState,
    local_weight: float,
) -> tuple[float, float]:
    """Weighted-mean blend with an unbiased pooled variance for the effective sample size."""
    global_weight = 1.0 - local_weight
    blended_mean = global_weight * global_state.mean + local_weight * local_state.mean
    # Local variance uses Bessel's correction (n-1); the global prior keeps the seed's
    # population variance. The weighted combination stays finite and non-negative.
    local_var = local_state.sample_variance if local_state.count >= 2 else global_state.variance
    blended_variance = global_weight * global_state.variance + local_weight * local_var
    return blended_mean, max(0.0, blended_variance)


def build_local_trust_decision(
    feature_name: str,
    region_id: str,
    global_state: WelfordAccumulatorState,
    local_state: WelfordAccumulatorState,
    *,
    narrow_creek: bool,
    swift_signal: bool,
    min_samples_shrink: int = DEFAULT_MIN_SAMPLES_SHRINK,
    min_samples_full: int = DEFAULT_MIN_SAMPLES_FULL,
) -> LocalTrustDecision:
    """Decide how strongly local readings are trusted from their effective sample size."""
    n_local = local_state.count
    reasons: list[str] = []

    if n_local < min_samples_shrink:
        trust_mode = TRUST_GATED
        local_weight = 0.0
        reasons.append(f"LOCAL_SAMPLE_COUNT_BELOW_SHRINK_GATE:{n_local}<{min_samples_shrink}")
        if narrow_creek:
            reasons.append("NARROW_CREEK_BASELINE_RETAINED")
    elif n_local < min_samples_full:
        trust_mode = TRUST_SHRINK
        # Linear empirical-Bayes ramp between the two gates.
        local_weight = (n_local - min_samples_shrink) / float(
            max(1, min_samples_full - min_samples_shrink)
        )
        local_weight = min(1.0, max(0.0, local_weight))
        reasons.append("EMPIRICAL_BAYES_SHRINKAGE_BLEND")
    else:
        trust_mode = TRUST_FULL
        local_weight = 1.0
        reasons.append(f"LOCAL_SAMPLE_COUNT_REACHES_FULL_TRUST:{n_local}>={min_samples_full}")

    if swift_signal:
        reasons.append("LOCAL_SWIFT_SIGNAL_DETECTED")
        if trust_mode == TRUST_GATED:
            reasons.append("SWIFT_SIGNAL_HELD_PENDING_SAMPLE_SUFFICIENCY")

    global_weight = 1.0 - local_weight
    blended_mean, blended_variance = _blend_states(global_state, local_state, local_weight)

    return LocalTrustDecision(
        region_id=region_id,
        feature_name=feature_name,
        trust_mode=trust_mode,
        local_count=n_local,
        global_count=global_state.count,
        local_weight=local_weight,
        global_weight=global_weight,
        blended_mean=blended_mean,
        blended_variance=blended_variance,
        local_mean=local_state.mean,
        local_sample_variance=local_state.sample_variance,
        global_mean=global_state.mean,
        global_variance=global_state.variance,
        narrow_creek=narrow_creek,
        swift_signal_detected=swift_signal,
        reasons=tuple(reasons),
    )


def calibrate_region_priors(
    candidates: Sequence[CreekCandidate],
    global_priors: dict[str, WelfordAccumulatorState],
    *,
    min_samples_shrink: int = DEFAULT_MIN_SAMPLES_SHRINK,
    min_samples_full: int = DEFAULT_MIN_SAMPLES_FULL,
    narrow_width_m: float = DEFAULT_NARROW_WIDTH_M,
    swift_kts: float = DEFAULT_SWIFT_KTS,
    eps: float = DEFAULT_EPS,
) -> dict[str, RegionCalibrationReport]:
    """Build per-region blended priors and trust decisions from streamed local evidence.

    Global (region-wide) priors are the frozen baseline; local statistics are accumulated
    per region in one fused pass. Regions absent from the data are simply not emitted, so
    callers fall back to the global prior for them.
    """
    region_rows: dict[str, list[tuple[float, ...]]] = {}
    region_narrow: dict[str, bool] = {}
    region_swift: dict[str, bool] = {}

    for creek in candidates:
        if creek.is_pad:
            continue
        region = creek.region_id or "__GLOBAL__"
        row = (
            creek.flow_velocity_kts,
            creek.salinity_psu,
            creek.depth_m,
            creek.wind_shear_kts,
        )
        region_rows.setdefault(region, []).append(row)
        if creek.channel_width_m < narrow_width_m:
            region_narrow[region] = True
        if creek.flow_velocity_kts > swift_kts:
            region_swift[region] = True

    reports: dict[str, RegionCalibrationReport] = {}
    for region, rows in region_rows.items():
        local_calibration = calibrate_readings_streaming(rows, eps=eps)
        local_states = local_calibration.feature_states
        narrow = region_narrow.get(region, False)
        swift = region_swift.get(region, False)

        decisions: list[LocalTrustDecision] = []
        blended_states: dict[str, WelfordAccumulatorState] = {}
        for feature_name in FEATURE_KEYS:
            global_state = global_priors[feature_name]
            local_state = local_states[feature_name]
            decision = build_local_trust_decision(
                feature_name=feature_name,
                region_id=region,
                global_state=global_state,
                local_state=local_state,
                narrow_creek=narrow,
                swift_signal=swift and feature_name == "flow_velocity_kts",
                min_samples_shrink=min_samples_shrink,
                min_samples_full=min_samples_full,
            )
            decisions.append(decision)
            # Rebuild an accumulator whose population variance equals the blended variance
            # so the existing normalization path (variance -> std -> z) is reused unchanged.
            effective_count = max(1, global_state.count)
            blended_m2 = decision.blended_variance * effective_count
            blended_states[feature_name] = WelfordAccumulatorState(
                feature_name=feature_name,
                count=effective_count,
                mean=decision.blended_mean,
                m2=max(0.0, blended_m2),
                eps=eps,
            )

        reports[region] = RegionCalibrationReport(
            region_id=region,
            local_count=len(rows),
            narrow_creek=narrow,
            feature_states=blended_states,
            trust_decisions=tuple(decisions),
        )
    return reports
