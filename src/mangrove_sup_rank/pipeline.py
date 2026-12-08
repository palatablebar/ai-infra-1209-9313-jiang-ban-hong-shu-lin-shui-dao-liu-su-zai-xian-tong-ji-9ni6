"""DAG-enforced orchestration pipeline and config_hash cache invalidation coordinator."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from mangrove_sup_rank import CODE_VERSION
from mangrove_sup_rank.channel_safety_ranker.service import (
    ChannelSafetyCache,
    rank_creek_candidates,
)
from mangrove_sup_rank.current_welford_norm.local_trust import calibrate_region_priors
from mangrove_sup_rank.current_welford_norm.service import (
    normalize_creek_features,
    priors_from_seed_dict,
)
from mangrove_sup_rank.current_welford_norm.contracts import DEFAULT_EPS
from mangrove_sup_rank.floodtide_rerank.service import (
    FloodtideRerankCache,
    rerank_for_floodtide,
)
from mangrove_sup_rank.flowband_div_mixer.service import diversify_creek_slate
from mangrove_sup_rank.mangrove_db import MangroveVaultStore
from mangrove_sup_rank.mangrove_policy_vault.contracts import (
    PolicyPublishResult,
    PolicyRollbackResult,
    PolicySnapshot,
)
from mangrove_sup_rank.mangrove_policy_vault.service import (
    ensure_vault_seeded,
    get_active_policy_snapshot,
    publish_policy_update,
    rollback_policy_version,
)
from mangrove_sup_rank.mangrove_rank_eval.service import evaluate_bench_slices
from mangrove_sup_rank.paddler_ctx_prep.service import intake_creek_candidates
from mangrove_sup_rank.sup_rank_journal.contracts import JournalExportReceipt
from mangrove_sup_rank.sup_rank_journal.service import (
    JournalExportCache,
    export_journal_bundle,
    record_ranking_decision,
    verify_journal_chain,
)


class CyclicPipelineError(ValueError):
    """Raised when a stage dependency graph contains a directed cycle."""

    def __init__(self, cycle_path: list[str]) -> None:
        self.cycle_path = cycle_path
        super().__init__(f"PIPELINE_CYCLE_DETECTED: {' -> '.join(cycle_path)}")


PIPELINE_STAGE_DAG: dict[str, tuple[str, ...]] = {
    "paddler_ctx_prep": (),
    "mangrove_policy_vault": (),
    "current_welford_norm": ("paddler_ctx_prep",),
    "channel_safety_ranker": ("paddler_ctx_prep", "current_welford_norm", "mangrove_policy_vault"),
    "flowband_div_mixer": ("channel_safety_ranker", "mangrove_policy_vault"),
    "floodtide_rerank": ("flowband_div_mixer", "mangrove_policy_vault"),
    "sup_rank_journal": ("floodtide_rerank", "mangrove_policy_vault"),
    "mangrove_rank_eval": ("floodtide_rerank", "paddler_ctx_prep"),
}


def validate_stage_dag(graph: dict[str, tuple[str, ...] | list[str]]) -> list[str]:
    """Verify directed acyclicity via 3-color DFS and return a deterministic topological order."""
    state: dict[str, int] = {}
    stack: list[str] = []
    topo: list[str] = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for dep in sorted(graph.get(node, ())):
            dep_state = state.get(dep, 0)
            if dep_state == 1:
                idx = stack.index(dep)
                raise CyclicPipelineError(stack[idx:] + [dep])
            if dep_state == 0:
                dfs(dep)
        stack.pop()
        state[node] = 2
        topo.append(node)

    for node_name in sorted(graph):
        if state.get(node_name, 0) == 0:
            dfs(node_name)
    return topo


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_policy_path() -> Path:
    env_path = os.environ.get("MANGROVE_POLICY_PATH")
    if env_path:
        return Path(env_path)
    return _project_root() / "configs" / "mangrove_policy.json"


def _default_seed_path() -> Path:
    env_path = os.environ.get("MANGROVE_SEED_PATH")
    if env_path:
        return Path(env_path)
    return _project_root() / "configs" / "mangrove_seed.json"


class MangroveSupPipeline:
    """Stateful orchestrator wiring all 8 independent subsystems and cache invalidation."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
    ) -> None:
        self.topo_order = validate_stage_dag(PIPELINE_STAGE_DAG)
        self.store = MangroveVaultStore(db_path=db_path)
        self.policy_path = Path(policy_path) if policy_path else _default_policy_path()
        self.seed_path = Path(seed_path) if seed_path else _default_seed_path()
        self.seed_config = self._load_seed_config()

        self.safety_cache = ChannelSafetyCache(code_version=CODE_VERSION)
        self.rerank_cache = FloodtideRerankCache(code_version=CODE_VERSION)
        self.journal_cache = JournalExportCache()

        ensure_vault_seeded(self.store, default_policy_path=self.policy_path)

    def _load_seed_config(self) -> dict[str, Any]:
        if self.seed_path.is_file():
            return json.loads(self.seed_path.read_text(encoding="utf-8"))
        return {
            "welford_priors": {},
            "scoring_weights": {},
        }

    def active_policy(self) -> PolicySnapshot:
        return get_active_policy_snapshot(self.store)

    def invalidate_downstream_caches(self, active_config_hash: str) -> dict[str, int]:
        """Evict stale entries from M3, M5, and M7 caches when config_hash changes."""
        evicted_m3 = self.safety_cache.invalidate_except(active_config_hash)
        evicted_m5 = self.rerank_cache.invalidate_except(active_config_hash)
        evicted_m7 = 1 if self.journal_cache.invalidate_on_config(active_config_hash) else 0
        return {
            "channel_safety_ranker": evicted_m3,
            "floodtide_rerank": evicted_m5,
            "sup_rank_journal": evicted_m7,
        }

    def publish_policy(
        self,
        new_payload: dict[str, Any],
        expected_version: int,
        note: str = "policy_update",
    ) -> PolicyPublishResult:
        result = publish_policy_update(
            self.store,
            new_payload=new_payload,
            expected_version=expected_version,
            note=note,
        )
        self.invalidate_downstream_caches(result.snapshot.config_hash)
        return result

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        note: str | None = None,
    ) -> PolicyRollbackResult:
        result = rollback_policy_version(
            self.store,
            target_version=target_version,
            expected_version=expected_version,
            note=note,
        )
        self.invalidate_downstream_caches(result.snapshot.config_hash)
        return result

    def run_ranking(
        self,
        raw_payload: dict[str, Any],
        freeze_priors: bool = True,
        record_journal: bool = True,
    ) -> dict[str, Any]:
        """Execute M1 -> M2 -> M3 -> M4 -> M5 -> M7 with config_hash cache invalidation."""
        snapshot = self.active_policy()
        self.invalidate_downstream_caches(snapshot.config_hash)

        intake = intake_creek_candidates(raw_payload)
        priors = self.seed_config.get("welford_priors") or {}
        trust_cfg = self.seed_config.get("local_trust") or {}
        region_reports = None
        region_prior_states = None
        if freeze_priors and priors and any(c.region_id for c in intake.accepted if not c.is_pad):
            global_states = priors_from_seed_dict(priors, eps=DEFAULT_EPS)
            region_reports = calibrate_region_priors(
                intake.accepted,
                global_priors=global_states,
                min_samples_shrink=int(trust_cfg.get("min_samples_shrink", 8)),
                min_samples_full=int(trust_cfg.get("min_samples_full", 30)),
                narrow_width_m=float(trust_cfg.get("narrow_width_m", 4.5)),
                swift_kts=float(
                    trust_cfg.get(
                        "swift_kts",
                        float(
                            (snapshot.payload.get("flow_band_thresholds") or {}).get(
                                "brisk_max_kts", 3.0
                            )
                        ),
                    )
                ),
                eps=DEFAULT_EPS,
            )
            region_prior_states = global_states
        norm_report = normalize_creek_features(
            intake_result=intake,
            priors=(region_prior_states or priors) if freeze_priors else None,
            flow_thresholds=snapshot.payload.get("flow_band_thresholds"),
            freeze_priors=freeze_priors,
            region_reports=region_reports,
        )
        safety_result = rank_creek_candidates(
            intake_result=intake,
            norm_report=norm_report,
            config_hash=snapshot.config_hash,
            weights=self.seed_config.get("scoring_weights"),
            calibration=snapshot.payload.get("calibration"),
            cache=self.safety_cache,
        )
        mix_result = diversify_creek_slate(
            safety_result=safety_result,
            policy_payload=snapshot.payload,
        )
        rerank_result = rerank_for_floodtide(
            mix_result=mix_result,
            policy_payload=snapshot.payload,
            departure_epoch_s=intake.paddler.departure_epoch_s,
            trip_end_epoch_s=intake.paddler.trip_end_epoch_s,
            config_hash=snapshot.config_hash,
            cache=self.rerank_cache,
        )

        journal_entry_dict: dict[str, Any] | None = None
        if record_journal:
            trust_evidence = [report.to_dict() for report in (region_reports or {}).values()]
            entry = record_ranking_decision(
                store=self.store,
                rerank_result=rerank_result,
                policy_snapshot=snapshot,
                ood_rejected_ids=[item.creek_id for item in safety_result.ood_rejected],
                quarantined_ids=[item.creek_id for item in intake.quarantined],
                local_trust_evidence=trust_evidence,
            )
            journal_entry_dict = entry.to_dict()

        return {
            "request_id": intake.request_id,
            "policy_version": snapshot.version,
            "config_hash": snapshot.config_hash,
            "backend_mode": self.store.backend_mode,
            "fallback_reason": self.store.fallback_reason,
            "cache_hits": {
                "channel_safety_ranker": safety_result.cache_hit,
                "floodtide_rerank": rerank_result.cache_hit,
            },
            "intake": intake.to_dict(),
            "normalization": norm_report.to_dict(),
            "safety_ranking": safety_result.to_dict(),
            "diversity_mix": mix_result.to_dict(),
            "floodtide_rerank": rerank_result.to_dict(),
            "journal_entry": journal_entry_dict,
        }

    def export_journal(self, export_path: str | Path) -> JournalExportReceipt:
        snapshot = self.active_policy()
        self.invalidate_downstream_caches(snapshot.config_hash)
        return export_journal_bundle(
            store=self.store,
            export_path=export_path,
            active_config_hash=snapshot.config_hash,
            cache=self.journal_cache,
        )

    def verify_journal(self) -> dict[str, Any]:
        entries = self.store.list_journal_entries()
        return verify_journal_chain(entries).to_dict()

    def run_eval(self, bench_payload: dict[str, Any]) -> dict[str, Any]:
        return evaluate_bench_slices(bench_payload).to_dict()
