"""Command-line interface for running marathon race ranking demos and policy management."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from marathon_race_rank.pipeline import MarathonRankingPipeline


def _default_sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="marathon_race_rank",
        description="Road-running race ranking, cutoff urgency, and tier-spread CLI.",
    )
    parser.add_argument("--db-path", default=None, help="Path to SQLite WAL state database.")
    parser.add_argument("--config-path", default=None, help="Path to policy JSON config.")

    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run standard city marathon ranking demo.")
    demo_cmd.add_argument("--sample-file", default=None, help="Override sample JSON path.")
    demo_cmd.add_argument("--top-k", type=int, default=8, help="Number of final ranked races.")

    deg_cmd = sub.add_parser("degraded", help="Run dirty/degraded edge-case diagnostic demo.")
    deg_cmd.add_argument("--sample-file", default=None, help="Override degraded JSON path.")

    pub_cmd = sub.add_parser("publish", help="Publish a new policy edition and invalidate caches.")
    pub_cmd.add_argument("--edition-id", required=True, help="New edition identifier.")
    pub_cmd.add_argument("--half-life", type=float, default=None, help="New cutoff half-life hours.")
    pub_cmd.add_argument("--mmr-lambda", type=float, default=None, help="New MMR lambda in [0,1].")
    pub_cmd.add_argument("--full-weight", type=float, default=None, help="New weight for Full 42k.")

    rb_cmd = sub.add_parser("rollback", help="Roll back to a previously saved policy edition.")
    rb_cmd.add_argument("--edition-id", required=True, help="Target edition identifier.")

    insp_cmd = sub.add_parser("inspect", help="Inspect active policy edition and recent audit logs.")
    insp_cmd.add_argument("--limit", type=int, default=10, help="Number of recent log entries.")
    return parser


def run_cli(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    pipeline = MarathonRankingPipeline(db_path=args.db_path, config_path=args.config_path)
    sample_dir = _default_sample_dir()

    if args.command == "demo":
        sample_path = Path(args.sample_file) if args.sample_file else sample_dir / "city_races_standard.json"
        return pipeline.run_sample_file(sample_path, top_k=args.top_k)

    if args.command == "degraded":
        sample_path = Path(args.sample_file) if args.sample_file else sample_dir / "degraded_edge_cases.json"
        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        scenario_outputs: dict[str, Any] = {}
        for scenario in payload.get("scenarios", []):
            name = str(scenario["scenario_id"])
            tmp_res = pipeline.rank_races(
                runner=_runner_from_scenario(scenario["runner"]),
                candidates=_candidates_from_scenario(scenario["candidates"]),
                now_utc=str(scenario["now_utc"]),
                top_k=int(scenario.get("top_k", 6)),
                relevance_map=scenario.get("relevance_map"),
            )
            scenario_outputs[name] = tmp_res
        return {
            "degraded_scenarios": len(scenario_outputs),
            "results": scenario_outputs,
        }

    if args.command == "publish":
        updates: dict[str, Any] = {}
        if args.half_life is not None:
            updates["cutoff_half_life_hours"] = args.half_life
        if args.mmr_lambda is not None:
            updates["mmr_lambda"] = args.mmr_lambda
        if args.full_weight is not None:
            active = pipeline.store.get_active_policy()
            tw = dict((active or {}).get("payload", {}).get("tier_weights", {}))
            tw["Full 42k"] = args.full_weight
            updates["tier_weights"] = tw
        return pipeline.publish_policy_edition(edition_id=args.edition_id, updates=updates)

    if args.command == "rollback":
        return pipeline.rollback_policy_edition(target_edition_id=args.edition_id)

    if args.command == "inspect":
        return {
            "active_policy": pipeline.store.get_active_policy(),
            "editions": pipeline.store.list_policy_editions(),
            "recent_runs": pipeline.log_service.list_recent_runs(limit=args.limit),
            "version_events": pipeline.log_service.list_version_events(limit=args.limit),
        }

    raise ValueError(f"Unsupported command: {args.command}")


def _runner_from_scenario(raw: dict[str, Any]):
    from marathon_race_rank.pipeline import runner_from_dict

    return runner_from_dict(raw)


def _candidates_from_scenario(items: Sequence[dict[str, Any]]):
    from marathon_race_rank.pipeline import candidate_from_dict

    return [candidate_from_dict(item) for item in items]


def main(argv: Sequence[str] | None = None) -> int:
    result = run_cli(argv)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
