"""End-to-end integration tests for pipeline DAG, CLI, live HTTP server, and fallback."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from mangrove_sup_rank.pipeline import (
    CyclicPipelineError,
    MangroveSupPipeline,
    PIPELINE_STAGE_DAG,
    validate_stage_dag,
)
from mangrove_sup_rank.server import create_server

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestEndToEnd(unittest.TestCase):
    def test_cli_demo_and_degraded_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cli_vault.sqlite"
            demo_proc = subprocess.run(
                [sys.executable, "-m", "mangrove_sup_rank.cli", "--db", str(db_path), "demo"],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            demo_out = json.loads(demo_proc.stdout)
            self.assertEqual(demo_out["mode"], "demo")
            self.assertTrue(demo_out["journal_chain"]["valid"])
            self.assertTrue(demo_out["repeat_cache_hits"]["channel_safety_ranker"])
            self.assertTrue(demo_out["repeat_cache_hits"]["floodtide_rerank"])

            deg_proc = subprocess.run(
                [sys.executable, "-m", "mangrove_sup_rank.cli", "--db", str(db_path), "degraded"],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            deg_out = json.loads(deg_proc.stdout)
            self.assertEqual(deg_out["mode"], "degraded")
            self.assertTrue(deg_out["stale_policy_probe"]["rejected"])
            self.assertGreaterEqual(deg_out["eval_empty_positive_slices"], 1)

    def test_live_http_server_routes_health_post_and_malformed_400(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "http_vault.sqlite"
            server = create_server(host="127.0.0.1", port=0, db_path=db_path)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    routes = json.loads(resp.read().decode("utf-8"))
                    self.assertGreaterEqual(len(routes["routes"]), 10)

                normal_bytes = (PROJECT_ROOT / "sample_data" / "creek_candidates_normal.json").read_bytes()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/rerank/floodtide",
                    data=normal_bytes,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    ranked = json.loads(resp.read().decode("utf-8"))
                    self.assertGreaterEqual(ranked["floodtide_rerank"]["final_count"], 1)
                    self.assertLessEqual(ranked["floodtide_rerank"]["max_flow_band_streak"], 1)

                bad_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/rerank/floodtide",
                    data=b"{not-valid-json",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as http_err:
                    urllib.request.urlopen(bad_req, timeout=3)
                self.assertEqual(http_err.exception.code, 400)
                err_body = json.loads(http_err.exception.read().decode("utf-8"))
                self.assertEqual(err_body["error"], "MALFORMED_JSON")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_policy_publish_propagates_config_hash_and_invalidates_three_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "prop_vault.sqlite"
            export_path = Path(tmp) / "journal_export.json"
            pipeline = MangroveSupPipeline(db_path=db_path)
            normal_payload = json.loads(
                (PROJECT_ROOT / "sample_data" / "creek_candidates_normal.json").read_text(encoding="utf-8")
            )

            r1 = pipeline.run_ranking(normal_payload)
            r2 = pipeline.run_ranking(normal_payload)
            j1 = pipeline.export_journal(export_path)
            j2 = pipeline.export_journal(export_path)
            self.assertFalse(r1["cache_hits"]["channel_safety_ranker"])
            self.assertTrue(r2["cache_hits"]["channel_safety_ranker"])
            self.assertTrue(r2["cache_hits"]["floodtide_rerank"])
            self.assertFalse(j1.cache_hit)
            self.assertTrue(j2.cache_hit)

            snap_v1 = pipeline.active_policy()
            updated = json.loads(json.dumps(snap_v1.payload))
            updated["slate_size"] = 4
            pub = pipeline.publish_policy(updated, expected_version=snap_v1.version, note="shrink_slate")
            self.assertEqual(pub.snapshot.version, 2)
            self.assertNotEqual(pub.snapshot.config_hash, snap_v1.config_hash)

            # After config_hash change, M3, M5, and M7 caches must all miss and recompute
            r3 = pipeline.run_ranking(normal_payload)
            j3 = pipeline.export_journal(export_path)
            self.assertFalse(r3["cache_hits"]["channel_safety_ranker"])
            self.assertFalse(r3["cache_hits"]["floodtide_rerank"])
            self.assertFalse(j3.cache_hit)
            self.assertEqual(r3["policy_version"], 2)
            self.assertEqual(r3["config_hash"], pub.snapshot.config_hash)

    def test_dag_cycle_detection_rejects_cyclic_graph(self) -> None:
        topo = validate_stage_dag(PIPELINE_STAGE_DAG)
        self.assertEqual(len(topo), len(PIPELINE_STAGE_DAG))

        cyclic_graph = {
            "stage_a": ("stage_b",),
            "stage_b": ("stage_c",),
            "stage_c": ("stage_a",),
        }
        with self.assertRaises(CyclicPipelineError) as ctx:
            validate_stage_dag(cyclic_graph)
        self.assertGreaterEqual(len(ctx.exception.cycle_path), 3)

    def test_unwritable_db_path_graceful_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Use a regular file as parent directory so SQLite open fails deterministically even as root
            blocker = Path(tmp) / "regular_file_blocker"
            blocker.write_text("not a directory", encoding="utf-8")
            unwritable_db = blocker / "nested_vault.sqlite"

            pipeline = MangroveSupPipeline(db_path=unwritable_db)
            self.assertEqual(pipeline.store.backend_mode, "memory_fallback")
            self.assertIsNotNone(pipeline.store.fallback_reason)

            normal_payload = json.loads(
                (PROJECT_ROOT / "sample_data" / "creek_candidates_normal.json").read_text(encoding="utf-8")
            )
            res = pipeline.run_ranking(normal_payload)
            self.assertEqual(res["backend_mode"], "memory_fallback")
            self.assertGreaterEqual(len(res["floodtide_rerank"]["final_slate"]), 1)

    def test_degraded_pipeline_isolates_invalid_and_ood_and_hazard_creeks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = MangroveSupPipeline(db_path=Path(tmp) / "deg.sqlite")
            deg_payload = json.loads(
                (PROJECT_ROOT / "sample_data" / "creek_candidates_degraded.json").read_text(encoding="utf-8")
            )
            res = pipeline.run_ranking(deg_payload, freeze_priors=True)
            quarantined_ids = {q["creek_id"] for q in res["intake"]["quarantined"]}
            ood_ids = {o["creek_id"] for o in res["safety_ranking"]["ood_rejected"]}
            excluded_ids = {e["creek_id"] for e in res["floodtide_rerank"]["excluded"]}
            final_ids = {f["creek_id"] for f in res["floodtide_rerank"]["final_slate"]}

            self.assertIn("CRK-INVALID-BOARD-06", quarantined_ids)
            self.assertIn("CRK-OOD-ESTUARY-99", ood_ids)
            self.assertIn("CRK-YANFENG-05", excluded_ids)
            self.assertIn("CRK-STALE-BUOY-05", excluded_ids)
            self.assertIn("CRK-DONGZHAI-02", final_ids)
            self.assertIn("CRK-VALID-SLACK-07", final_ids)


if __name__ == "__main__":
    unittest.main()
