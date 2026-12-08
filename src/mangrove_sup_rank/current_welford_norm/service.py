"""Welford one-pass variance stabilization preventing cancellation and zero-variance div0."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Any, Iterable

from mangrove_sup_rank.paddler_ctx_prep.contracts import CreekCandidate, IntakeBatchResult

from .contracts import (
    DEFAULT_EPS,
    FEATURE_KEYS,
    NormalizationBatchReport,
    NormalizedCreekFeatures,
    WelfordAccumulatorState,
)


def welford_one_pass(values: Iterable[float], feature_name: str, eps: float = DEFAULT_EPS) -> WelfordAccumulatorState:
    """Compute mean and M2 in one numerically stable pass without E[x^2]-E[x]^2 cancellation."""
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError("EPS_MUST_BE_POSITIVE_FINITE")
    count = 0
    mean = 0.0
    m2 = 0.0
    for raw in values:
        x = float(raw)
        if not math.isfinite(x):
            continue
        count += 1
        delta = x - mean
        mean += delta / float(count)
        delta2 = x - mean
        m2 += delta * delta2
    return WelfordAccumulatorState(
        feature_name=feature_name,
        count=count,
        mean=mean,
        m2=max(0.0, m2),
        eps=eps,
    )


def decimal_welford_oracle(values: Iterable[float], eps: float = DEFAULT_EPS) -> tuple[float, float, float]:
    """50-digit Decimal oracle for Welford mean, population variance, and eps-stabilized std."""
    ctx = getcontext()
    prev_prec = ctx.prec
    ctx.prec = 50
    try:
        seq = [Decimal(str(float(v))) for v in values if math.isfinite(float(v))]
        if not seq:
            return 0.0, 0.0, math.sqrt(eps)
        count = 0
        mean = Decimal("0")
        m2 = Decimal("0")
        for x in seq:
            count += 1
            delta = x - mean
            mean += delta / Decimal(count)
            delta2 = x - mean
            m2 += delta * delta2
        var = max(Decimal("0"), m2 / Decimal(count))
        std = (var + Decimal(str(eps))).sqrt()
        return float(mean), float(var), float(std)
    finally:
        ctx.prec = prev_prec


# Relative snap tolerance (fraction of the threshold) applied at band boundaries so that a
# reading reported in m/s or km/h and converted back to knots lands on the same band as the
# native-knot reading of the identical physical speed. Thresholds themselves stay in knots.
BAND_BOUNDARY_TOLERANCE = 1e-9


def _snap_to_threshold(value: float, threshold: float, tol: float = BAND_BOUNDARY_TOLERANCE) -> float:
    """Snap a value onto a band threshold when the gap is within floating-point tolerance."""
    if threshold == 0.0:
        return value
    if abs(value - threshold) <= tol * max(1.0, abs(threshold)):
        return threshold
    return value


def classify_flow_band(flow_velocity_kts: float, thresholds: dict[str, Any] | None = None) -> str:
    """Map water velocity in knots into discrete paddling flow-speed bands.

    Boundary comparisons use a relative tolerance, making the classification invariant to
    the reporting unit: the same physical speed yields the same band whether it arrived in
    knots, m/s or km/h after canonical conversion.
    """
    cfg = thresholds or {}
    slack_max = float(cfg.get("slack_max_kts", 0.8))
    moderate_max = float(cfg.get("moderate_max_kts", 1.8))
    brisk_max = float(cfg.get("brisk_max_kts", 3.0))
    velocity = float(flow_velocity_kts)
    velocity = _snap_to_threshold(velocity, slack_max)
    velocity = _snap_to_threshold(velocity, moderate_max)
    velocity = _snap_to_threshold(velocity, brisk_max)
    if velocity <= slack_max:
        return "slack"
    if velocity <= moderate_max:
        return "moderate"
    if velocity <= brisk_max:
        return "brisk"
    return "swift"


def fit_welford_priors(
    candidates: Iterable[CreekCandidate],
    eps: float = DEFAULT_EPS,
) -> dict[str, WelfordAccumulatorState]:
    """Fit Welford accumulator states across non-pad creek candidates."""
    non_pad = [c for c in candidates if not c.is_pad]
    return {
        "flow_velocity_kts": welford_one_pass((c.flow_velocity_kts for c in non_pad), "flow_velocity_kts", eps),
        "salinity_psu": welford_one_pass((c.salinity_psu for c in non_pad), "salinity_psu", eps),
        "depth_m": welford_one_pass((c.depth_m for c in non_pad), "depth_m", eps),
        "wind_shear_kts": welford_one_pass((c.wind_shear_kts for c in non_pad), "wind_shear_kts", eps),
    }


def priors_from_seed_dict(seed_priors: dict[str, Any], eps: float = DEFAULT_EPS) -> dict[str, WelfordAccumulatorState]:
    """Build frozen Welford accumulator states from serialized seed prior parameters."""
    states: dict[str, WelfordAccumulatorState] = {}
    for key in FEATURE_KEYS:
        entry = seed_priors.get(key) or {}
        states[key] = WelfordAccumulatorState(
            feature_name=key,
            count=max(1, int(entry.get("count", 1))),
            mean=float(entry.get("mean", 0.0)),
            m2=max(0.0, float(entry.get("m2", 1.0))),
            eps=float(entry.get("eps", eps)),
        )
    return states


def _normalize_single(
    creek: CreekCandidate,
    states: dict[str, WelfordAccumulatorState],
    thresholds: dict[str, Any] | None,
    used_frozen_prior: bool,
    trust_mode: str | None = None,
) -> NormalizedCreekFeatures:
    if creek.is_pad:
        return NormalizedCreekFeatures(
            creek_id=creek.creek_id,
            z_flow_velocity=0.0,
            z_salinity=0.0,
            z_depth=0.0,
            z_wind_shear=0.0,
            z_l2_norm=0.0,
            flow_band="pad",
            is_pad=True,
            used_frozen_prior=used_frozen_prior,
            variance_floor_triggered=False,
            region_id=creek.region_id,
            velocity_unit=creek.flow_velocity_unit,
            trust_mode=None,
        )

    st_flow = states["flow_velocity_kts"]
    st_sal = states["salinity_psu"]
    st_dep = states["depth_m"]
    st_wind = states["wind_shear_kts"]

    z_flow = (creek.flow_velocity_kts - st_flow.mean) / st_flow.std
    z_sal = (creek.salinity_psu - st_sal.mean) / st_sal.std
    z_dep = (creek.depth_m - st_dep.mean) / st_dep.std
    z_wind = (creek.wind_shear_kts - st_wind.mean) / st_wind.std
    z_norm = math.sqrt(z_flow * z_flow + z_sal * z_sal + z_dep * z_dep + z_wind * z_wind)

    floor_hit = any(st.variance < 1e-12 for st in (st_flow, st_sal, st_dep, st_wind))
    band = classify_flow_band(creek.flow_velocity_kts, thresholds)

    return NormalizedCreekFeatures(
        creek_id=creek.creek_id,
        z_flow_velocity=z_flow,
        z_salinity=z_sal,
        z_depth=z_dep,
        z_wind_shear=z_wind,
        z_l2_norm=z_norm,
        flow_band=band,
        is_pad=False,
        used_frozen_prior=used_frozen_prior,
        variance_floor_triggered=floor_hit,
        region_id=creek.region_id,
        velocity_unit=creek.flow_velocity_unit,
        trust_mode=trust_mode,
    )


def normalize_creek_features(
    intake_result: IntakeBatchResult,
    priors: dict[str, WelfordAccumulatorState] | dict[str, Any] | None = None,
    flow_thresholds: dict[str, Any] | None = None,
    freeze_priors: bool = True,
    eps: float = DEFAULT_EPS,
    region_reports: dict[str, Any] | None = None,
) -> NormalizationBatchReport:
    """Normalize hydrological features with frozen priors (batch-invariant) or Welford batch stats.

    When ``region_reports`` (output of the local-prior trust gate) is supplied, each creek is
    normalized against its region's blended prior; the trust mode and region are attached to
    every normalized item and the full trust evidence is exported on the batch report.
    """
    if freeze_priors and priors is not None:
        if priors and isinstance(next(iter(priors.values())), WelfordAccumulatorState):
            states = dict(priors)  # type: ignore[arg-type]
        else:
            states = priors_from_seed_dict(priors, eps=eps)  # type: ignore[arg-type]
        mode = "frozen_prior_invariant"
        used_frozen = True
    else:
        states = fit_welford_priors(intake_result.accepted, eps=eps)
        mode = "welford_batch_calibrated"
        used_frozen = False

    base_states = states
    zero_var = tuple(sorted(k for k, st in base_states.items() if st.variance < 1e-12))

    trust_mode_by_region: dict[str, str] = {}
    if region_reports:
        for region, report in region_reports.items():
            flow_decision = next(
                (d for d in report.trust_decisions if d.feature_name == "flow_velocity_kts"),
                None,
            )
            trust_mode_by_region[region] = flow_decision.trust_mode if flow_decision else "gated"

    normalized = tuple(
        _normalize_single(
            creek,
            states=(
                region_reports[creek.region_id or "__GLOBAL__"].feature_states
                if region_reports and (creek.region_id or "__GLOBAL__") in region_reports
                else base_states
            ),
            thresholds=flow_thresholds,
            used_frozen_prior=used_frozen,
            trust_mode=(
                trust_mode_by_region.get(creek.region_id or "__GLOBAL__")
                if region_reports
                else None
            ),
        )
        for creek in intake_result.accepted
    )
    return NormalizationBatchReport(
        request_id=intake_result.request_id,
        normalized=normalized,
        feature_states=base_states,
        mode=mode,
        zero_variance_features=zero_var,
        region_trust=tuple(region_reports.values()) if region_reports else (),
    )
