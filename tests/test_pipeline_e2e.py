"""End-to-end pipeline, CLI, HTTP API router, and read-only path fallback tests."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from marathon_race_rank.cli import run_cli
from marathon_race_rank.core import resolve_writable_path
from marathon_race_rank.pipeline import MarathonRankingPipeline
from marathon_race_rank.server import create_app


SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestPipelineE2E(unittest.TestCase):
    def test_e2e_standard_sample_pipeline(self) -> None:
        """E2E pipeline processes sample_data/city_races_standard.json with diversity & cutoff rules."""
        with tempfile.TemporaryDirectory() as tmp:
            pipe = MarathonRankingPipeline(db_path=Path(tmp) / "e2e.sqlite3")
            out = pipe.run_sample_file(SAMPLE_DIR / "city_races_standard.json")
            ranked = out["ranked_races"]
            self.assertEqual(len(ranked), 8)
            tiers = {r["distance_tier"] for r in ranked}
            self.assertGreaterEqual(len(tiers), 3)
            # Closed boundary race (reg_close == now_utc) must be excluded.
            closed_ids = {w["race_id"] for w in out["filtered_windows"]}
            self.assertIn("race-closed-12", closed_ids)
            self.assertNotIn("race-closed-12", {r["race_id"] for r in ranked})
            # Organizer cap rule R-CITY-HOST-02 (cap=2) must limit org_metro_athletics.
            metro_count = sum(1 for r in ranked if r["organizer_id"] == "org_metro_athletics")
            self.assertLessEqual(metro_count, 2)
            self.assertEqual(out["metrics"]["status_code"], "OK")

    def test_e2e_degraded_sample_ood_and_empty_pool(self) -> None:
        """E2E degraded dataset rejects OOD non-running events and handles empty pool safely."""
        with tempfile.TemporaryDirectory() as tmp:
            res = run_cli(["--db-path", str(Path(tmp) / "deg.sqlite3"), "degraded"])
            self.assertEqual(res["degraded_scenarios"], 2)
            mix = res["results"]["ood_and_boundary_cutoff_mix"]
            ood_ids = {item["race_id"] for item in mix["filtered_ood"]}
            self.assertEqual(ood_ids, {"ood-swim-01", "ood-cycling-02"})

            empty_scen = res["results"]["empty_candidate_pool_safe_metrics"]
            self.assertEqual(empty_scen["ranked_races"], [])
            self.assertEqual(empty_scen["metrics"]["status_code"], "EMPTY_CANDIDATES")
            self.assertEqual(empty_scen["metrics"]["ndcg_at_k"], 0.0)

    def test_cli_demo_publish_rollback_inspect_lifecycle(self) -> None:
        """CLI subcommands demo, publish, rollback, inspect execute end-to-end on shared SQLite DB."""
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "cli.sqlite3")
            demo_out = run_cli(["--db-path", db, "demo"])
            self.assertEqual(demo_out["policy_edition"], "ed-2026-spring-v1")

            pub_out = run_cli(
                ["--db-path", db, "publish", "--edition-id", "ed-2026-flash", "--half-life", "18.0", "--mmr-lambda", "0.5"]
            )
            self.assertEqual(pub_out["edition_id"], "ed-2026-flash")
            self.assertEqual(len(pub_out["invalidated_modules"]), 3)

            rb_out = run_cli(["--db-path", db, "rollback", "--edition-id", "ed-2026-spring-v1"])
            self.assertEqual(rb_out["edition_id"], "ed-2026-spring-v1")

            insp_out = run_cli(["--db-path", db, "inspect", "--limit", "5"])
            self.assertEqual(insp_out["active_policy"]["edition_id"], "ed-2026-spring-v1")
            self.assertGreaterEqual(len(insp_out["recent_runs"]), 1)
            self.assertGreaterEqual(len(insp_out["version_events"]), 2)

    def test_http_router_health_routes_and_rerank(self) -> None:
        """HTTP router dispatch serves /healthz, /routes, /api/v1/races/rerank, and /logs."""
        with tempfile.TemporaryDirectory() as tmp:
            router = create_app(db_path=Path(tmp) / "api.sqlite3")
            st_h, health = router.dispatch("GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(health["status"], "ok")

            st_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            self.assertGreaterEqual(len(routes["routes"]), 10)

            sample_payload = json.loads((SAMPLE_DIR / "city_races_standard.json").read_text(encoding="utf-8"))
            st_rr, rerank_res = router.dispatch("POST", "/api/v1/races/rerank", sample_payload)
            self.assertEqual(st_rr, 200)
            self.assertEqual(len(rerank_res["ranked_races"]), 8)

            st_logs, logs_res = router.dispatch("GET", "/api/v1/races/logs?limit=5")
            self.assertEqual(st_logs, 200)
            self.assertEqual(len(logs_res["recent_runs"]), 1)

    def test_http_router_module_endpoints_and_policy_publish(self) -> None:
        """HTTP router exposes independent module endpoints and policy publish/rollback."""
        with tempfile.TemporaryDirectory() as tmp:
            router = create_app(db_path=Path(tmp) / "mods.sqlite3")
            sample_payload = json.loads((SAMPLE_DIR / "city_races_standard.json").read_text(encoding="utf-8"))

            st_s, scored = router.dispatch(
                "POST",
                "/api/v1/races/score",
                {"runner": sample_payload["runner"], "candidates": sample_payload["candidates"][:3]},
            )
            self.assertEqual(st_s, 200)
            self.assertEqual(len(scored["scores"]), 3)

            st_q, quotas = router.dispatch("POST", "/api/v1/races/quotas", {"total_slots": 9})
            self.assertEqual(st_q, 200)
            self.assertEqual(quotas["total_allocated"], 9)

            st_p, pub = router.dispatch(
                "POST",
                "/api/v1/races/policy/publish",
                {"edition_id": "ed-api-v2", "updates": {"cutoff_half_life_hours": 16.0}},
            )
            self.assertEqual(st_p, 200)
            self.assertEqual(pub["edition_id"], "ed-api-v2")

    def test_http_router_validation_and_not_found(self) -> None:
        """HTTP router returns 400 on missing required fields and 404 on unknown paths."""
        with tempfile.TemporaryDirectory() as tmp:
            router = create_app(db_path=Path(tmp) / "err.sqlite3")
            st_bad, err_body = router.dispatch("POST", "/api/v1/races/rerank", {"candidates": []})
            self.assertEqual(st_bad, 400)
            self.assertEqual(err_body["error"], "MISSING_FIELD")

            st_404, _ = router.dispatch("GET", "/api/v1/races/nonexistent")
            self.assertEqual(st_404, 404)

    def test_runner_profiles_multi_persona_ranking(self) -> None:
        """Different runner profiles from runner_profiles.json receive tailored top recommendations."""
        profiles_doc = json.loads((SAMPLE_DIR / "runner_profiles.json").read_text(encoding="utf-8"))
        races_doc = json.loads((SAMPLE_DIR / "city_races_standard.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            pipe = MarathonRankingPipeline(db_path=Path(tmp) / "profiles.sqlite3")
            from marathon_race_rank.pipeline import candidate_from_dict, runner_from_dict

            cands = [candidate_from_dict(c) for c in races_doc["candidates"]]
            elite_res = pipe.rank_races(runner_from_dict(profiles_doc["profiles"][0]), cands, races_doc["now_utc"], top_k=6)
            trail_res = pipe.rank_races(runner_from_dict(profiles_doc["profiles"][2]), cands, races_doc["now_utc"], top_k=6)
            self.assertEqual(elite_res["ranked_races"][0]["distance_tier"], "Full 42k")
            self.assertEqual(trail_res["ranked_races"][0]["distance_tier"], "Trail 50k")

    def test_readonly_path_fallback_to_tempdir(self) -> None:
        """Unwritable path safely falls back to a writable temporary directory."""
        with tempfile.TemporaryDirectory() as tmp:
            ro_dir = Path(tmp) / "ro_parent"
            ro_dir.mkdir()
            ro_dir.chmod(0o555)
            blocker_file = Path(tmp) / "blocking_file"
            blocker_file.write_text("sentinel", encoding="utf-8")
            try:
                resolved_blocked = resolve_writable_path(blocker_file / "state.sqlite3")
                self.assertNotEqual(resolved_blocked.parent, blocker_file)
                self.assertTrue(resolved_blocked.parent.exists())

                resolved = resolve_writable_path(ro_dir / "state.sqlite3")
                if os.geteuid() != 0:
                    self.assertNotEqual(resolved.parent, ro_dir)
                self.assertTrue(resolved.parent.exists())
            finally:
                ro_dir.chmod(0o755)
