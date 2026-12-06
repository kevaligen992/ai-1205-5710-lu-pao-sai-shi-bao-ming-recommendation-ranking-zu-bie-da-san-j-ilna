"""Standard-library ThreadingHTTPServer and pure dispatch router for marathon race ranking."""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from marathon_race_rank.core import PolicyConflictError
from marathon_race_rank.distance_tier_spread import RerankCandidateInput
from marathon_race_rank.lottery_cutoff_decay import RegistrationWindowInput
from marathon_race_rank.organizer_cap_window import AllocationRequest
from marathon_race_rank.pipeline import (
    MarathonRankingPipeline,
    candidate_from_dict,
    rules_from_dicts,
    runner_from_dict,
)
from marathon_race_rank.runner_fatigue_guard import FatigueFusionInput


ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Health and active policy edition check"},
    {"method": "GET", "path": "/routes", "summary": "List available API routes"},
    {"method": "POST", "path": "/api/v1/races/score", "summary": "Score pace compatibility and filter OOD events"},
    {"method": "POST", "path": "/api/v1/races/cutoff", "summary": "Evaluate half-open windows and cutoff urgency"},
    {"method": "POST", "path": "/api/v1/races/quotas", "summary": "Allocate Hamilton quotas and resolve rules"},
    {"method": "POST", "path": "/api/v1/races/fatigue", "summary": "Calibrate heterogeneous signals with IPS & fatigue"},
    {"method": "POST", "path": "/api/v1/races/diversify", "summary": "Apply sliding-window distance-tier MMR spread"},
    {"method": "POST", "path": "/api/v1/races/rerank", "summary": "Execute full ranking pipeline and log audit receipt"},
    {"method": "POST", "path": "/api/v1/races/policy/publish", "summary": "Publish policy edition and invalidate caches"},
    {"method": "POST", "path": "/api/v1/races/policy/rollback", "summary": "Roll back active policy edition"},
    {"method": "POST", "path": "/api/v1/races/boards/build", "summary": "Build a policy-pinned race leaderboard from the recommendation entry sample"},
    {"method": "GET", "path": "/api/v1/races/boards", "summary": "List leaderboards with their pinned policy editions"},
    {"method": "GET", "path": "/api/v1/races/boards/{board_id}", "summary": "Fetch one board and its ordered score rows"},
    {"method": "POST", "path": "/api/v1/races/boards/request", "summary": "Adjudicate board delivery under emergency rollback (serve/fallback/recompute)"},
    {"method": "GET", "path": "/api/v1/races/logs", "summary": "Inspect recent rerank runs and version events"},
)


class MarathonAPIRouter:
    """Pure HTTP request dispatcher enabling zero-port-conflict unit tests and HTTP serving."""

    def __init__(self, pipeline: MarathonRankingPipeline) -> None:
        self.pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method/path/payload tuple to the corresponding module or pipeline."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()
        body = payload or {}

        try:
            if verb == "GET" and path == "/healthz":
                active = self.pipeline.store.get_active_policy()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "marathon-race-rank",
                    "edition_id": (active or {}).get("edition_id"),
                    "config_hash": (active or {}).get("config_hash"),
                }

            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)}

            if verb == "GET" and path == "/api/v1/races/logs":
                limit = int(query.get("limit", ["20"])[0])
                return HTTPStatus.OK, {
                    "recent_runs": self.pipeline.log_service.list_recent_runs(limit=limit),
                    "version_events": self.pipeline.log_service.list_version_events(limit=limit),
                }

            if verb == "POST" and path == "/api/v1/races/score":
                runner = runner_from_dict(body["runner"])
                candidates = [candidate_from_dict(c) for c in body.get("candidates", [])]
                temp = body.get("temperature")
                scored = self.pipeline.pace_service.score_batch(
                    runner,
                    candidates,
                    temperature=float(temp) if temp is not None else None,
                )
                return HTTPStatus.OK, {"scores": [s.to_dict() for s in scored]}

            if verb == "POST" and path == "/api/v1/races/cutoff":
                windows = [
                    RegistrationWindowInput(
                        race_id=str(w["race_id"]),
                        reg_open_utc=str(w["reg_open_utc"]),
                        reg_close_utc=str(w["reg_close_utc"]),
                    )
                    for w in body.get("windows", [])
                ]
                res = self.pipeline.cutoff_service.score_cutoffs(windows, now_utc=str(body["now_utc"]))
                return HTTPStatus.OK, {"cutoffs": [r.to_dict() for r in res]}

            if verb == "POST" and path == "/api/v1/races/quotas":
                req = None
                if "weights" in body:
                    req = AllocationRequest(
                        total_slots=int(body.get("total_slots", 10)),
                        weights={str(k): float(v) for k, v in body["weights"].items()},
                        caps={str(k): int(v) for k, v in body.get("caps", {}).items()},
                        floors={str(k): int(v) for k, v in body.get("floors", {}).items()},
                    )
                rules = rules_from_dicts(body.get("rules"))
                alloc = self.pipeline.cap_service.allocate_tier_quotas(
                    request=req,
                    total_slots=int(body.get("total_slots", 10)),
                    rules=rules,
                )
                return HTTPStatus.OK, alloc.to_dict()

            if verb == "POST" and path == "/api/v1/races/fatigue":
                inputs = [
                    FatigueFusionInput(
                        race_id=str(item["race_id"]),
                        utility_score=float(item["utility_score"]),
                        urgency_score=float(item["urgency_score"]),
                        historical_slot=int(item.get("historical_slot", 1)),
                        propensity_override=item.get("propensity_override"),
                        prior_exposures=int(item.get("prior_exposures", 0)),
                        dismissed_count=int(item.get("dismissed_count", 0)),
                    )
                    for item in body.get("items", [])
                ]
                fused = self.pipeline.fatigue_service.fuse_and_penalize(inputs)
                return HTTPStatus.OK, {"fused": [f.to_dict() for f in fused]}

            if verb == "POST" and path == "/api/v1/races/diversify":
                cands = [
                    RerankCandidateInput(
                        race_id=str(c["race_id"]),
                        distance_tier=str(c["distance_tier"]),
                        organizer_id=str(c.get("organizer_id", "org_default")),
                        city=str(c.get("city", "Unknown")),
                        base_score=float(c["base_score"]),
                        feature_vec=tuple(float(v) for v in c.get("feature_vec", ())),
                    )
                    for c in body.get("candidates", [])
                ]
                diversified = self.pipeline.spread_service.rerank(
                    candidates=cands,
                    top_k=int(body.get("top_k", 8)),
                    tier_quotas=body.get("tier_quotas"),
                    organizer_caps=body.get("organizer_caps"),
                )
                return HTTPStatus.OK, {"diversified": [d.to_dict() for d in diversified]}

            if verb == "POST" and path == "/api/v1/races/rerank":
                runner = runner_from_dict(body["runner"])
                candidates = [candidate_from_dict(c) for c in body.get("candidates", [])]
                rules = rules_from_dicts(body.get("rules"))
                out = self.pipeline.rank_races(
                    runner=runner,
                    candidates=candidates,
                    now_utc=str(body["now_utc"]),
                    top_k=int(body.get("top_k", 8)),
                    rules=rules,
                    relevance_map=body.get("relevance_map"),
                    run_id=body.get("run_id"),
                )
                return HTTPStatus.OK, out

            if verb == "POST" and path == "/api/v1/races/policy/publish":
                out = self.pipeline.publish_policy_edition(
                    edition_id=str(body["edition_id"]),
                    updates=dict(body.get("updates", {})),
                    base_edition_id=body.get("base_edition_id"),
                )
                return HTTPStatus.OK, out

            if verb == "POST" and path == "/api/v1/races/policy/rollback":
                out = self.pipeline.rollback_policy_edition(target_edition_id=str(body["edition_id"]))
                return HTTPStatus.OK, out

            if verb == "POST" and path == "/api/v1/races/boards/build":
                runner = runner_from_dict(body["runner"])
                candidates = [candidate_from_dict(c) for c in body.get("candidates", [])]
                rules = rules_from_dicts(body.get("rules"))
                out = self.pipeline.build_race_board(
                    runner=runner,
                    candidates=candidates,
                    now_utc=str(body["now_utc"]),
                    top_k=int(body.get("top_k", 8)),
                    rules=rules,
                    relevance_map=body.get("relevance_map"),
                    scope_key=body.get("scope_key"),
                    pinned_edition_id=body.get("pinned_edition_id"),
                )
                return HTTPStatus.OK, out

            if verb == "GET" and path == "/api/v1/races/boards":
                boards = self.pipeline.list_race_boards(
                    scope_key=query.get("scope_key", [None])[0],
                    policy_edition=query.get("policy_edition", [None])[0],
                    include_rows=query.get("include_rows", ["true"])[0].lower() != "false",
                    limit=int(query.get("limit", ["50"])[0]),
                )
                return HTTPStatus.OK, {"boards": boards}

            if verb == "POST" and path == "/api/v1/races/boards/request":
                out = self.pipeline.request_race_board(board_id=str(body["board_id"]))
                return HTTPStatus.OK, out

            if verb == "GET" and path.startswith("/api/v1/races/boards/"):
                board_id = path.rsplit("/", 1)[-1]
                board = self.pipeline.get_race_board(board_id)
                if board is None:
                    return HTTPStatus.NOT_FOUND, {"error": "BOARD_NOT_FOUND", "board_id": board_id}
                return HTTPStatus.OK, board

            return HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path, "method": verb}
        except KeyError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "MISSING_FIELD", "detail": str(exc)}
        except PolicyConflictError as exc:
            return HTTPStatus.CONFLICT, {
                "error": "POLICY_CONFLICT",
                "detail": str(exc),
                "expected_edition_id": exc.expected_edition_id,
                "actual_edition_id": exc.actual_edition_id,
            }
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "VALIDATION_ERROR", "detail": str(exc)}


def create_app(
    db_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> MarathonAPIRouter:
    """Create a configured MarathonAPIRouter backed by SQLite WAL persistence."""
    pipeline = MarathonRankingPipeline(db_path=db_path, config_path=config_path)
    return MarathonAPIRouter(pipeline=pipeline)


def serve_http(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> None:
    """Start ThreadingHTTPServer exposing all marathon ranking endpoints."""
    router = create_app(db_path=db_path, config_path=config_path)

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, data = router.dispatch("GET", self.path, None)
            self._send_json(status, data)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "INVALID_JSON", "detail": str(exc)})
                return
            status, data = router.dispatch("POST", self.path, body if isinstance(body, dict) else {})
            self._send_json(status, data)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Marathon Race Rank HTTP API Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--config-path", default=None)
    args = parser.parse_args()
    serve_http(host=args.host, port=args.port, db_path=args.db_path, config_path=args.config_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
