"""Standard-library ThreadingHTTPServer JSON API for mangrove_sup_rank."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from mangrove_sup_rank.channel_safety_ranker.service import rank_creek_candidates
from mangrove_sup_rank.current_welford_norm.service import normalize_creek_features
from mangrove_sup_rank.flowband_div_mixer.service import diversify_creek_slate
from mangrove_sup_rank.mangrove_db import StalePolicyVersionError
from mangrove_sup_rank.paddler_ctx_prep.service import intake_creek_candidates
from mangrove_sup_rank.pipeline import MangroveSupPipeline

ROUTE_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "module": "server", "summary": "Service liveness and policy hash"},
    {"method": "GET", "path": "/routes", "module": "server", "summary": "Registered HTTP API routes"},
    {"method": "GET", "path": "/api/policy", "module": "mangrove_policy_vault", "summary": "Active policy and version history"},
    {"method": "POST", "path": "/api/policy/publish", "module": "mangrove_policy_vault", "summary": "Publish policy with optimistic lock"},
    {"method": "POST", "path": "/api/policy/rollback", "module": "mangrove_policy_vault", "summary": "Rollback policy to historical version"},
    {"method": "POST", "path": "/api/creeks/intake", "module": "paddler_ctx_prep", "summary": "Validate paddler context and creek candidates"},
    {"method": "POST", "path": "/api/features/normalize", "module": "current_welford_norm", "summary": "Welford hydrological feature normalization"},
    {"method": "POST", "path": "/api/rank/score", "module": "channel_safety_ranker", "summary": "Batch-invariant fine ranking and Helmholtz OOD check"},
    {"method": "POST", "path": "/api/rank/diversify", "module": "flowband_div_mixer", "summary": "Flow-band quota allocation and canopy scatter"},
    {"method": "POST", "path": "/api/rerank/floodtide", "module": "floodtide_rerank", "summary": "End-to-end ranking with half-open floodtide window filter"},
    {"method": "POST", "path": "/api/journal/export", "module": "sup_rank_journal", "summary": "Verify chain and atomically export journal JSON"},
    {"method": "POST", "path": "/api/eval/run", "module": "mangrove_rank_eval", "summary": "Evaluate offline NDCG@k, ILD, and window compliance"},
)


class MangroveHTTPApp:
    """Pure request dispatcher wrapping MangroveSupPipeline for unit tests and HTTP serving."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.pipeline = MangroveSupPipeline(db_path=db_path)

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        path = urlparse(raw_path).path
        verb = method.upper()

        if verb == "GET" and path == "/healthz":
            snap = self.pipeline.active_policy()
            return 200, {
                "status": "ok",
                "service": "mangrove-sup-rank",
                "policy_version": snap.version,
                "config_hash": snap.config_hash,
                "backend_mode": snap.backend_mode,
            }

        if verb == "GET" and path == "/routes":
            return 200, {"routes": list(ROUTE_MANIFEST)}

        if verb == "GET" and path == "/api/policy":
            snap = self.pipeline.active_policy()
            return 200, {
                "active": snap.to_dict(),
                "history": self.pipeline.store.list_policy_versions(),
            }

        if verb != "POST":
            return 404, {"error": "ROUTE_NOT_FOUND", "method": verb, "path": path}

        if not isinstance(payload, dict):
            return 400, {"error": "INVALID_JSON_OBJECT_BODY"}

        try:
            if path == "/api/creeks/intake":
                return 200, intake_creek_candidates(payload).to_dict()

            if path == "/api/features/normalize":
                snap = self.pipeline.active_policy()
                intake = intake_creek_candidates(payload)
                freeze = bool(payload.get("freeze_priors", True))
                priors = self.pipeline.seed_config.get("welford_priors") or {}
                norm = normalize_creek_features(
                    intake_result=intake,
                    priors=priors if freeze else None,
                    flow_thresholds=snap.payload.get("flow_band_thresholds"),
                    freeze_priors=freeze,
                )
                return 200, norm.to_dict()

            if path == "/api/rank/score":
                snap = self.pipeline.active_policy()
                self.pipeline.invalidate_downstream_caches(snap.config_hash)
                intake = intake_creek_candidates(payload)
                freeze = bool(payload.get("freeze_priors", True))
                priors = self.pipeline.seed_config.get("welford_priors") or {}
                norm = normalize_creek_features(
                    intake_result=intake,
                    priors=priors if freeze else None,
                    flow_thresholds=snap.payload.get("flow_band_thresholds"),
                    freeze_priors=freeze,
                )
                ranked = rank_creek_candidates(
                    intake_result=intake,
                    norm_report=norm,
                    config_hash=snap.config_hash,
                    weights=self.pipeline.seed_config.get("scoring_weights"),
                    calibration=snap.payload.get("calibration"),
                    cache=self.pipeline.safety_cache,
                )
                return 200, ranked.to_dict()

            if path == "/api/rank/diversify":
                snap = self.pipeline.active_policy()
                self.pipeline.invalidate_downstream_caches(snap.config_hash)
                intake = intake_creek_candidates(payload)
                priors = self.pipeline.seed_config.get("welford_priors") or {}
                norm = normalize_creek_features(
                    intake_result=intake,
                    priors=priors,
                    flow_thresholds=snap.payload.get("flow_band_thresholds"),
                    freeze_priors=True,
                )
                ranked = rank_creek_candidates(
                    intake_result=intake,
                    norm_report=norm,
                    config_hash=snap.config_hash,
                    weights=self.pipeline.seed_config.get("scoring_weights"),
                    calibration=snap.payload.get("calibration"),
                    cache=self.pipeline.safety_cache,
                )
                mixed = diversify_creek_slate(ranked, snap.payload)
                return 200, mixed.to_dict()

            if path == "/api/rerank/floodtide":
                freeze = bool(payload.get("freeze_priors", True))
                record = bool(payload.get("record_journal", True))
                return 200, self.pipeline.run_ranking(payload, freeze_priors=freeze, record_journal=record)

            if path == "/api/policy/publish":
                if "expected_version" not in payload or "policy" not in payload:
                    return 400, {"error": "MISSING_EXPECTED_VERSION_OR_POLICY"}
                expected_ver = int(payload["expected_version"])
                note = str(payload.get("note", "api_publish"))
                res = self.pipeline.publish_policy(payload["policy"], expected_version=expected_ver, note=note)
                return 200, res.to_dict()

            if path == "/api/policy/rollback":
                if "target_version" not in payload or "expected_version" not in payload:
                    return 400, {"error": "MISSING_TARGET_OR_EXPECTED_VERSION"}
                res = self.pipeline.rollback_policy(
                    target_version=int(payload["target_version"]),
                    expected_version=int(payload["expected_version"]),
                    note=payload.get("note"),
                )
                return 200, res.to_dict()

            if path == "/api/journal/export":
                default_dir = Path(os.environ.get("MANGROVE_JOURNAL_DIR", tempfile.gettempdir()))
                export_path = str(payload.get("export_path") or (default_dir / "mangrove_journal_bundle.json"))
                receipt = self.pipeline.export_journal(export_path)
                return 200, receipt.to_dict()

            if path == "/api/eval/run":
                return 200, self.pipeline.run_eval(payload)

            return 404, {"error": "ROUTE_NOT_FOUND", "method": verb, "path": path}

        except StalePolicyVersionError as exc:
            return 409, {
                "error": "STALE_POLICY_VERSION",
                "expected_version": exc.expected_version,
                "actual_version": exc.actual_version,
                "detail": str(exc),
            }
        except (ValueError, TypeError, KeyError) as exc:
            return 400, {"error": "BAD_REQUEST", "detail": str(exc)}


def make_http_handler(app: MangroveHTTPApp) -> type[BaseHTTPRequestHandler]:
    """Bind a MangroveHTTPApp instance to a BaseHTTPRequestHandler subclass."""

    class MangroveRequestHandler(BaseHTTPRequestHandler):
        server_version = "MangroveSupRank/0.1"

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = (json.dumps(body, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            status, body = app.dispatch("GET", self.path)
            self._send_json(status, body)

        def do_POST(self) -> None:  # noqa: N802
            length_raw = self.headers.get("Content-Length", "0")
            try:
                length = int(length_raw)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "INVALID_CONTENT_LENGTH"})
                return
            raw_bytes = self.rfile.read(max(0, length))
            if not raw_bytes.strip():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "EMPTY_REQUEST_BODY"})
                return
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "MALFORMED_JSON", "detail": str(exc)})
                return
            if not isinstance(parsed, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON_ROOT_MUST_BE_OBJECT"})
                return
            status, body = app.dispatch("POST", self.path, parsed)
            self._send_json(status, body)

    return MangroveRequestHandler


def create_server(host: str = "127.0.0.1", port: int = 8000, db_path: str | Path | None = None) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given host/port and DB path."""
    app = MangroveHTTPApp(db_path=db_path)
    handler_cls = make_http_handler(app)
    return ThreadingHTTPServer((host, port), handler_cls)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start mangrove_sup_rank HTTP server")
    parser.add_argument("--host", default=os.environ.get("MANGROVE_HTTP_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MANGROVE_HTTP_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("SUP_VAULT_DB", "/tmp/mangrove_sup_vault.sqlite"))
    args = parser.parse_args(argv)

    server = create_server(host=args.host, port=args.port, db_path=args.db)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
