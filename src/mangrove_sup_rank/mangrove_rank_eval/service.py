"""Offline ranking evaluation with safe empty-positive handling and ILD scatter metrics."""

from __future__ import annotations

import math
from typing import Any, Sequence

from mangrove_sup_rank.floodtide_rerank.contracts import FloodtideRerankResult

from .contracts import EvalBenchReport, SliceEvalMetrics


def compute_dcg(relevances: Sequence[float], k: int) -> float:
    """Compute Discounted Cumulative Gain at cutoff k."""
    if k <= 0 or not relevances:
        return 0.0
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        gain = (2.0 ** float(rel)) - 1.0
        discount = math.log2(idx + 1.0)
        total += gain / discount
    return total


def compute_ndcg(
    predicted_relevances: Sequence[float],
    ideal_relevances: Sequence[float],
    k: int,
) -> tuple[float | None, str]:
    """Compute NDCG@k with explicit safe semantics when ideal DCG is zero."""
    if k <= 0:
        return None, "INVALID_CUTOFF_K"
    if not predicted_relevances:
        return None, "EMPTY_PREDICTION_SLATE"
    ideal_sorted = sorted((float(x) for x in ideal_relevances), reverse=True)
    idcg = compute_dcg(ideal_sorted, k)
    if idcg <= 0.0:
        return None, "EMPTY_POSITIVES_SKIPPED"
    dcg = compute_dcg(predicted_relevances, k)
    return min(1.0, max(0.0, dcg / idcg)), "OK"


def compute_ild(items: Sequence[dict[str, Any]], k: int) -> float:
    """Compute Intra-List Diversity (ILD@k) across flow_band and canopy_type pairs."""
    top = list(items[: max(0, k)])
    n = len(top)
    if n < 2:
        return 0.0
    pair_sum = 0.0
    pair_count = 0
    for i in range(n):
        for j in range(i + 1, n):
            band_diff = 1.0 if top[i].get("flow_band") != top[j].get("flow_band") else 0.0
            canopy_diff = 1.0 if top[i].get("canopy_type") != top[j].get("canopy_type") else 0.0
            pair_sum += 0.5 * band_diff + 0.5 * canopy_diff
            pair_count += 1
    return pair_sum / float(pair_count) if pair_count > 0 else 0.0


def _compute_slice_ece(items: Sequence[dict[str, Any]], num_bins: int = 5) -> float:
    if not items:
        return 0.0
    n = len(items)
    ece = 0.0
    for b in range(num_bins):
        lo = b / float(num_bins)
        hi = (b + 1) / float(num_bins)
        bucket = [
            item for item in items
            if (lo <= float(item.get("predicted_prob", 0.0)) < hi)
            or (b == num_bins - 1 and float(item.get("predicted_prob", 0.0)) == 1.0)
        ]
        if not bucket:
            continue
        avg_p = sum(float(it.get("predicted_prob", 0.0)) for it in bucket) / len(bucket)
        avg_y = sum(float(it.get("empirical_hit", 0.0)) for it in bucket) / len(bucket)
        ece += (len(bucket) / float(n)) * abs(avg_p - avg_y)
    return ece


def evaluate_bench_slices(bench_payload: dict[str, Any]) -> EvalBenchReport:
    """Evaluate offline benchmark slices safely across normal and empty-positive buckets."""
    bench_id = str(bench_payload.get("bench_id", "BENCH-MANGROVE"))
    k = max(1, int(bench_payload.get("k", 5)))
    raw_slices = bench_payload.get("slices") or []

    metrics: list[SliceEvalMetrics] = []
    for raw in raw_slices:
        items = list(raw.get("ranked_items") or [])
        pred_rels = [float(it.get("relevance", 0.0)) for it in items]
        ideal_rels = list(raw.get("ideal_relevances") or pred_rels)
        ndcg, status_code = compute_ndcg(pred_rels, ideal_rels, k)
        empty_pos = status_code in {"EMPTY_POSITIVES_SKIPPED", "EMPTY_PREDICTION_SLATE"}
        ild = compute_ild(items, k)
        if items:
            compliant = sum(1 for it in items[:k] if not bool(it.get("in_hazard_window", False)))
            compliance_rate = compliant / float(len(items[:k]))
        else:
            compliance_rate = 1.0
        ece = _compute_slice_ece(items[:k])

        metrics.append(
            SliceEvalMetrics(
                slice_id=str(raw.get("slice_id", "SLICE")),
                query_id=str(raw.get("query_id", "Q")),
                paddler_skill=str(raw.get("paddler_skill", "intermediate")),
                k=k,
                ndcg_at_k=ndcg,
                ild_at_k=ild,
                window_compliance_rate=compliance_rate,
                ece=ece,
                empty_positive_slice=empty_pos,
                status_code=status_code,
            )
        )

    valid_ndcgs = [m.ndcg_at_k for m in metrics if m.ndcg_at_k is not None]
    macro_ndcg = sum(valid_ndcgs) / len(valid_ndcgs) if valid_ndcgs else 0.0
    macro_ild = sum(m.ild_at_k for m in metrics) / len(metrics) if metrics else 0.0
    mean_comp = sum(m.window_compliance_rate for m in metrics) / len(metrics) if metrics else 1.0
    mean_ece = sum(m.ece for m in metrics) / len(metrics) if metrics else 0.0

    return EvalBenchReport(
        bench_id=bench_id,
        k=k,
        total_slices=len(metrics),
        non_empty_slices=len(valid_ndcgs),
        empty_positive_slices=sum(1 for m in metrics if m.empty_positive_slice),
        macro_ndcg_at_k=macro_ndcg,
        macro_ild_at_k=macro_ild,
        mean_window_compliance=mean_comp,
        mean_ece=mean_ece,
        slices=tuple(metrics),
    )


def evaluate_live_slate(
    rerank_result: FloodtideRerankResult,
    relevance_map: dict[str, float],
    k: int = 5,
) -> SliceEvalMetrics:
    """Evaluate a live FloodtideRerankResult against ground-truth relevance judgments."""
    items = [
        {
            "creek_id": item.creek_id,
            "flow_band": item.flow_band,
            "canopy_type": item.canopy_type,
            "predicted_prob": item.calibrated_prob,
            "empirical_hit": 1 if relevance_map.get(item.creek_id, 0.0) > 0 else 0,
            "in_hazard_window": False,
        }
        for item in rerank_result.final_slate
    ]
    pred_rels = [float(relevance_map.get(item.creek_id, 0.0)) for item in rerank_result.final_slate]
    ideal_rels = sorted((float(v) for v in relevance_map.values()), reverse=True)
    ndcg, status_code = compute_ndcg(pred_rels, ideal_rels, k)
    return SliceEvalMetrics(
        slice_id=f"LIVE-{rerank_result.request_id}",
        query_id=rerank_result.request_id,
        paddler_skill="live",
        k=k,
        ndcg_at_k=ndcg,
        ild_at_k=compute_ild(items, k),
        window_compliance_rate=1.0,
        ece=_compute_slice_ece(items[:k]),
        empty_positive_slice=(status_code != "OK"),
        status_code=status_code,
    )
