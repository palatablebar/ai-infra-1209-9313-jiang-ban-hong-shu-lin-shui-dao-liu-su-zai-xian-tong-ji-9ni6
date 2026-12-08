"""Command-line interface for mangrove tide-creek SUP ranking, policy vault, and evaluation."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from mangrove_sup_rank.mangrove_db import StalePolicyVersionError
from mangrove_sup_rank.pipeline import MangroveSupPipeline


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cmd_demo(pipeline: MangroveSupPipeline) -> dict[str, Any]:
    sample_path = _project_root() / "sample_data" / "creek_candidates_normal.json"
    bench_path = _project_root() / "sample_data" / "creek_eval_bench.json"
    first_run = pipeline.run_ranking(_load_json(sample_path), freeze_priors=True, record_journal=True)
    second_run = pipeline.run_ranking(_load_json(sample_path), freeze_priors=True, record_journal=False)
    eval_report = pipeline.run_eval(_load_json(bench_path))
    chain_report = pipeline.verify_journal()
    return {
        "mode": "demo",
        "first_run": first_run,
        "repeat_cache_hits": second_run["cache_hits"],
        "journal_chain": chain_report,
        "eval_summary": {
            "macro_ndcg_at_k": eval_report["macro_ndcg_at_k"],
            "macro_ild_at_k": eval_report["macro_ild_at_k"],
            "mean_window_compliance": eval_report["mean_window_compliance"],
            "empty_positive_slices": eval_report["empty_positive_slices"],
        },
    }


def cmd_degraded(pipeline: MangroveSupPipeline) -> dict[str, Any]:
    degraded_path = _project_root() / "sample_data" / "creek_candidates_degraded.json"
    bench_path = _project_root() / "sample_data" / "creek_eval_bench.json"

    deg_payload = _load_json(degraded_path)
    result_invariant = pipeline.run_ranking(deg_payload, freeze_priors=True, record_journal=True)
    result_welford_batch = pipeline.run_ranking(deg_payload, freeze_priors=False, record_journal=False)

    # Probe optimistic locking rejection against active policy
    active = pipeline.active_policy()
    stale_rejected = False
    stale_error = ""
    try:
        pipeline.publish_policy(active.payload, expected_version=max(0, active.version - 1), note="stale_probe")
    except StalePolicyVersionError as exc:
        stale_rejected = True
        stale_error = str(exc)

    eval_report = pipeline.run_eval(_load_json(bench_path))
    return {
        "mode": "degraded",
        "ranking_result": result_invariant,
        "welford_batch_norm_zero_var": result_welford_batch["normalization"]["zero_variance_features"],
        "stale_policy_probe": {
            "rejected": stale_rejected,
            "error": stale_error,
        },
        "eval_empty_positive_slices": eval_report["empty_positive_slices"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mangrove-sup-rank",
        description="SUP mangrove tide-creek fine ranking, diversity scatter, and floodtide reranking CLI",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("SUP_VAULT_DB") or str(Path(tempfile.gettempdir()) / "mangrove_sup_vault.sqlite"),
        help="Path to SQLite WAL vault database",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run normal mangrove tide-creek ranking and eval demo")
    sub.add_parser("degraded", help="Run degraded hydrological, OOD, boundary, and stale-lock scenarios")

    p_rank = sub.add_parser("rank", help="Rank a candidate creek JSON payload")
    p_rank.add_argument("--input", required=True, help="Path to request JSON file")
    p_rank.add_argument("--batch-norm", action="store_true", help="Fit Welford stats across batch instead of frozen priors")

    p_eval = sub.add_parser("eval", help="Run offline NDCG@k and ILD benchmark evaluation")
    p_eval.add_argument("--input", required=True, help="Path to benchmark JSON file")

    p_policy = sub.add_parser("policy", help="Inspect or manage policy vault versions")
    p_policy.add_argument("--action", choices=("show", "history", "rollback"), default="show")
    p_policy.add_argument("--target-version", type=int, default=1)
    p_policy.add_argument("--expected-version", type=int, default=1)

    p_journal = sub.add_parser("journal", help="Verify or atomically export hash-chained journal")
    p_journal.add_argument("--export", default="", help="Optional output path for atomic JSON bundle export")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pipeline = MangroveSupPipeline(db_path=args.db)

    if args.command == "demo":
        output = cmd_demo(pipeline)
    elif args.command == "degraded":
        output = cmd_degraded(pipeline)
    elif args.command == "rank":
        output = pipeline.run_ranking(_load_json(args.input), freeze_priors=not args.batch_norm)
    elif args.command == "eval":
        output = pipeline.run_eval(_load_json(args.input))
    elif args.command == "policy":
        if args.action == "show":
            output = pipeline.active_policy().to_dict()
        elif args.action == "history":
            output = {"versions": pipeline.store.list_policy_versions()}
        else:
            res = pipeline.rollback_policy(
                target_version=args.target_version,
                expected_version=args.expected_version,
            )
            output = res.to_dict()
    elif args.command == "journal":
        if args.export:
            output = pipeline.export_journal(args.export).to_dict()
        else:
            output = pipeline.verify_journal()
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2

    sys.stdout.write(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
