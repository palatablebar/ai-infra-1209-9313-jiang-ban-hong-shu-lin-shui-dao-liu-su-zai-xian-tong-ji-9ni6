"""Batch-invariant single-sample fine ranker with shifted Softmax and Helmholtz OOD gate."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, getcontext
from typing import Any, Sequence

from mangrove_sup_rank.current_welford_norm.contracts import (
    NormalizationBatchReport,
    NormalizedCreekFeatures,
)
from mangrove_sup_rank.paddler_ctx_prep.contracts import CreekCandidate, IntakeBatchResult

from .contracts import (
    DEFAULT_CALIBRATION,
    DEFAULT_WEIGHTS,
    CalibrationFitResult,
    RankedCreekScore,
    SafetyRankResult,
)


def shifted_logsumexp(logits: Sequence[float]) -> float:
    """Compute log(sum(exp(x_i))) safely for extreme logits (e.g. +-500)."""
    if not logits:
        raise ValueError("EMPTY_LOGITS")
    finite = [float(x) for x in logits]
    if any(not math.isfinite(x) for x in finite):
        raise ValueError("NON_FINITE_LOGIT")
    max_val = max(finite)
    sum_exp = sum(math.exp(x - max_val) for x in finite)
    return max_val + math.log(sum_exp)


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Compute temperature-scaled Softmax shifted by max logit to avoid overflow/underflow."""
    if not logits:
        return []
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("TEMPERATURE_MUST_BE_POSITIVE")
    scaled = [float(x) / temperature for x in logits]
    lse = shifted_logsumexp(scaled)
    probs = [math.exp(s - lse) for s in scaled]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        n = len(probs)
        return [1.0 / n] * n
    return [p / total for p in probs]


def decimal_logsumexp_softmax_oracle(
    logits: Sequence[float],
    temperature: float = 1.0,
) -> tuple[float, list[float]]:
    """50-digit Decimal oracle for LogSumExp and Softmax accuracy verification."""
    ctx = getcontext()
    prev_prec = ctx.prec
    ctx.prec = 50
    try:
        t_dec = Decimal(str(float(temperature)))
        scaled = [Decimal(str(float(x))) / t_dec for x in logits]
        m = max(scaled)
        exps = [(s - m).exp() for s in scaled]
        sum_exp = sum(exps, Decimal("0"))
        lse = m + sum_exp.ln()
        probs = [float(e / sum_exp) for e in exps]
        return float(lse), probs
    finally:
        ctx.prec = prev_prec


def _sigmoid_stable(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 500.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -500.0))
    return z / (1.0 + z)


def helmholtz_free_energy(regime_logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy E(x) = -T * LogSumExp(logits / T) for OOD detection."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("TEMPERATURE_MUST_BE_POSITIVE")
    scaled = [float(v) / temperature for v in regime_logits]
    return -temperature * shifted_logsumexp(scaled)


def compute_ece(probs: Sequence[float], labels: Sequence[int], num_bins: int = 5) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    if len(probs) != len(labels) or not probs:
        return 0.0
    n = len(probs)
    ece = 0.0
    for b in range(num_bins):
        lo = b / float(num_bins)
        hi = (b + 1) / float(num_bins)
        bucket = [
            (float(p), int(y))
            for p, y in zip(probs, labels)
            if (lo <= p < hi) or (b == num_bins - 1 and p == 1.0)
        ]
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / float(n)) * abs(avg_conf - avg_acc)
    return ece


def fit_temperature_scaling(
    raw_logits: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 5,
) -> CalibrationFitResult:
    """Find temperature T >= 1.0 on [0.5, 4.0] grid that minimizes NLL & ECE."""
    if len(raw_logits) != len(labels) or not raw_logits:
        return CalibrationFitResult(temperature=1.0, ece_before=0.0, ece_after=0.0, sample_count=0)
    base_probs = [_sigmoid_stable(x) for x in raw_logits]
    ece_before = compute_ece(base_probs, labels, num_bins=num_bins)

    best_t = 1.0
    best_nll = float("inf")
    best_ece = ece_before
    for step in range(5, 41):
        t_cand = step / 10.0
        probs = [_sigmoid_stable(x / t_cand) for x in raw_logits]
        nll = 0.0
        for p, y in zip(probs, labels):
            p_clamped = min(max(p, 1e-12), 1.0 - 1e-12)
            nll -= y * math.log(p_clamped) + (1 - y) * math.log(1.0 - p_clamped)
        nll /= len(probs)
        ece = compute_ece(probs, labels, num_bins=num_bins)
        if nll < best_nll - 1e-9 or (abs(nll - best_nll) <= 1e-9 and ece < best_ece):
            best_nll = nll
            best_t = t_cand
            best_ece = ece

    return CalibrationFitResult(
        temperature=best_t,
        ece_before=round(ece_before, 6),
        ece_after=round(best_ece, 6),
        sample_count=len(raw_logits),
    )


class ChannelSafetyCache:
    """In-process stage cache keyed by (code_version, config_hash, input_digest)."""

    def __init__(self, code_version: str = "mangrove_sup_rank-0.1.0") -> None:
        self.code_version = code_version
        self._entries: dict[str, SafetyRankResult] = {}

    def build_key(self, config_hash: str, intake_result: IntakeBatchResult) -> str:
        sig = json.dumps(
            {
                "code_version": self.code_version,
                "config_hash": config_hash,
                "request_id": intake_result.request_id,
                "paddler": {
                    "skill": intake_result.paddler.skill_level,
                    "board_ft": intake_result.paddler.board_length_ft,
                    "dep": intake_result.paddler.departure_utc,
                },
                "creeks": [
                    (c.creek_id, c.flow_velocity_kts, c.salinity_psu, c.base_relevance_logit, c.is_pad)
                    for c in intake_result.accepted
                ],
            },
            sort_keys=True,
        )
        return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]

    def get(self, key: str) -> SafetyRankResult | None:
        return self._entries.get(key)

    def put(self, key: str, result: SafetyRankResult) -> None:
        self._entries[key] = result

    def invalidate_except(self, active_config_hash: str) -> int:
        stale_keys = [k for k, v in self._entries.items() if v.config_hash != active_config_hash]
        for k in stale_keys:
            del self._entries[k]
        return len(stale_keys)


def _score_single_creek(
    creek: CreekCandidate,
    norm: NormalizedCreekFeatures,
    preferred_canopies: tuple[str, ...],
    weights: dict[str, float],
    calibration: dict[str, float],
) -> RankedCreekScore:
    """Score a single creek candidate without reading any peer sample statistics."""
    temperature = float(calibration.get("temperature", DEFAULT_CALIBRATION["temperature"]))
    ood_energy_threshold = float(
        calibration.get("ood_energy_threshold", DEFAULT_CALIBRATION["ood_energy_threshold"])
    )
    ood_z_norm_limit = float(
        calibration.get("ood_z_norm_limit", DEFAULT_CALIBRATION["ood_z_norm_limit"])
    )

    flow_fit_term = -abs(norm.z_flow_velocity)
    salinity_stability_term = -0.5 * abs(norm.z_salinity)
    depth_clearance_term = min(1.5, norm.z_depth)
    wind_shear_term = max(0.0, norm.z_wind_shear)
    canopy_hit = creek.canopy_type in preferred_canopies
    canopy_bonus = 0.20 if canopy_hit else 0.0

    # Clamp base_relevance_logit contribution gently for ranking utility while preserving
    # raw_logit for shifted LogSumExp / Softmax extreme tests.
    bounded_base = max(-8.0, min(8.0, creek.base_relevance_logit))

    safety_logit = (
        float(weights.get("base_logit", DEFAULT_WEIGHTS["base_logit"])) * bounded_base
        + float(weights.get("flow_fit", DEFAULT_WEIGHTS["flow_fit"])) * flow_fit_term
        + float(weights.get("salinity_stability", DEFAULT_WEIGHTS["salinity_stability"])) * salinity_stability_term
        + float(weights.get("depth_clearance", DEFAULT_WEIGHTS["depth_clearance"])) * depth_clearance_term
        + float(weights.get("wind_shear_penalty", DEFAULT_WEIGHTS["wind_shear_penalty"])) * wind_shear_term
        + float(weights.get("board_match_bonus", DEFAULT_WEIGHTS["board_match_bonus"])) * creek.board_fit_bonus
        + float(weights.get("skill_headroom_bonus", DEFAULT_WEIGHTS["skill_headroom_bonus"])) * float(creek.skill_headroom)
        + canopy_bonus
    )

    # Regime logits for Helmholtz free-energy OOD detection.
    # For normal creeks within the hydrological envelope, regime logits sit near 0..+2,
    # keeping E(x) negative or small; extreme OOD creeks push all regime logits negative,
    # driving E(x) = -T * LogSumExp(regime_logits / T) above ood_energy_threshold.
    regime_logits = (
        1.8 - 1.15 * abs(norm.z_flow_velocity) - 0.85 * abs(norm.z_wind_shear),
        1.4 - 0.95 * abs(norm.z_salinity) - 0.75 * abs(norm.z_depth),
    )
    free_energy = helmholtz_free_energy(regime_logits, temperature=temperature)
    calibrated_prob = _sigmoid_stable(safety_logit / temperature)

    ood_reason: str | None = None
    ood_rejected = False
    if free_energy > ood_energy_threshold or norm.z_l2_norm > ood_z_norm_limit:
        ood_rejected = True
        ood_reason = "OOD_HYDRO_ENVELOPE"

    return RankedCreekScore(
        creek_id=creek.creek_id,
        creek_name=creek.creek_name,
        flow_band=norm.flow_band,
        canopy_type=creek.canopy_type,
        raw_logit=creek.base_relevance_logit,
        safety_score=safety_logit,
        calibrated_prob=calibrated_prob,
        slate_attention_weight=0.0,
        helmholtz_energy=free_energy,
        z_l2_norm=norm.z_l2_norm,
        ood_rejected=ood_rejected,
        ood_reason=ood_reason,
        preferred_canopy_hit=canopy_hit,
        telemetry_epoch_s=creek.telemetry_epoch_s,
        exposure_rank=creek.exposure_rank,
        is_pad=False,
    )


def rank_creek_candidates(
    intake_result: IntakeBatchResult,
    norm_report: NormalizationBatchReport,
    config_hash: str,
    weights: dict[str, float] | None = None,
    calibration: dict[str, float] | None = None,
    cache: ChannelSafetyCache | None = None,
) -> SafetyRankResult:
    """Rank valid creeks with batch-invariant per-sample scoring and OOD energy gating."""
    if cache is not None:
        cache_key = cache.build_key(config_hash, intake_result)
        cached = cache.get(cache_key)
        if cached is not None and cached.config_hash == config_hash:
            return SafetyRankResult(
                request_id=cached.request_id,
                config_hash=cached.config_hash,
                cache_hit=True,
                temperature=cached.temperature,
                ranked_eligible=cached.ranked_eligible,
                ood_rejected=cached.ood_rejected,
                pad_masked_count=cached.pad_masked_count,
            )

    w_cfg = dict(DEFAULT_WEIGHTS)
    if weights:
        w_cfg.update(weights)
    c_cfg = dict(DEFAULT_CALIBRATION)
    if calibration:
        c_cfg.update(calibration)
    temperature = float(c_cfg["temperature"])

    norm_by_id = {item.creek_id: item for item in norm_report.normalized}
    eligible_raw: list[RankedCreekScore] = []
    ood_raw: list[RankedCreekScore] = []
    pad_masked_count = 0

    for creek in intake_result.accepted:
        if creek.is_pad:
            pad_masked_count += 1
            continue
        norm = norm_by_id[creek.creek_id]
        scored = _score_single_creek(
            creek=creek,
            norm=norm,
            preferred_canopies=intake_result.paddler.preferred_canopies,
            weights=w_cfg,
            calibration=c_cfg,
        )
        if scored.ood_rejected:
            ood_raw.append(scored)
        else:
            eligible_raw.append(scored)

    # Shifted Softmax computed strictly over non-pad eligible creeks
    if eligible_raw:
        slate_weights = shifted_softmax([item.raw_logit for item in eligible_raw], temperature=temperature)
        eligible_with_weights = [
            RankedCreekScore(
                creek_id=item.creek_id,
                creek_name=item.creek_name,
                flow_band=item.flow_band,
                canopy_type=item.canopy_type,
                raw_logit=item.raw_logit,
                safety_score=item.safety_score,
                calibrated_prob=item.calibrated_prob,
                slate_attention_weight=slate_w,
                helmholtz_energy=item.helmholtz_energy,
                z_l2_norm=item.z_l2_norm,
                ood_rejected=item.ood_rejected,
                ood_reason=item.ood_reason,
                preferred_canopy_hit=item.preferred_canopy_hit,
                telemetry_epoch_s=item.telemetry_epoch_s,
                exposure_rank=item.exposure_rank,
                is_pad=False,
            )
            for item, slate_w in zip(eligible_raw, slate_weights)
        ]
    else:
        eligible_with_weights = []

    eligible_sorted = tuple(
        sorted(
            eligible_with_weights,
            key=lambda x: (-x.safety_score, -x.calibrated_prob, x.creek_id),
        )
    )
    ood_sorted = tuple(sorted(ood_raw, key=lambda x: (-x.helmholtz_energy, x.creek_id)))

    result = SafetyRankResult(
        request_id=intake_result.request_id,
        config_hash=config_hash,
        cache_hit=False,
        temperature=temperature,
        ranked_eligible=eligible_sorted,
        ood_rejected=ood_sorted,
        pad_masked_count=pad_masked_count,
    )
    if cache is not None:
        cache.put(cache.build_key(config_hash, intake_result), result)
    return result
