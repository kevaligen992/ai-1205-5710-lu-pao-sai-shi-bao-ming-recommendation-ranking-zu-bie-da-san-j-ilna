"""End-to-end orchestration pipeline connecting all seven marathon ranking subpackages."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Sequence

from marathon_race_rank.core import RaceSQLiteStore, load_policy_config
from marathon_race_rank.distance_tier_spread import (
    DistanceTierSpreadService,
    RerankCandidateInput,
)
from marathon_race_rank.lottery_cutoff_decay import (
    LotteryCutoffService,
    RegistrationWindowInput,
    WindowStatus,
)
from marathon_race_rank.marathon_rerank_log import (
    MarathonRerankLogService,
)
from marathon_race_rank.organizer_cap_window import (
    OrganizerCapService,
    PriorityRule,
)
from marathon_race_rank.pace_utility_scorer import (
    PaceUtilityService,
    RaceCandidate,
    RunnerProfile,
)
from marathon_race_rank.race_leaderboard import (
    BoardScoreRecord,
    RaceLeaderboardService,
    assert_board_pins_single_edition,
    compute_sample_fingerprint,
    snapshot_from_active,
    snapshot_from_edition,
)
from marathon_race_rank.race_leaderboard.contracts import PolicySnapshot
from marathon_race_rank.race_rank_versioner import RaceRankVersionerService
from marathon_race_rank.runner_fatigue_guard import (
    FatigueFusionInput,
    RunnerFatigueService,
)


def runner_from_dict(raw: dict[str, Any]) -> RunnerProfile:
    """Construct RunnerProfile from JSON/dict payload."""
    return RunnerProfile(
        runner_id=str(raw["runner_id"]),
        target_distance_km=float(raw.get("target_distance_km", 42.195)),
        weekly_mileage_km=float(raw.get("weekly_mileage_km", 45.0)),
        pb_marathon_min=float(raw.get("pb_marathon_min", 215.0)),
        pb_half_min=float(raw.get("pb_half_min", 98.0)),
        elevation_tolerance_m=float(raw.get("elevation_tolerance_m", 400.0)),
        preferred_tiers=tuple(raw.get("preferred_tiers", ("Full 42k", "Half 21k"))),
        calibration_temperature=float(raw.get("calibration_temperature", 1.25)),
    )


def candidate_from_dict(raw: dict[str, Any]) -> RaceCandidate:
    """Construct RaceCandidate from JSON/dict payload."""
    return RaceCandidate(
        race_id=str(raw["race_id"]),
        title=str(raw.get("title", raw["race_id"])),
        city=str(raw.get("city", "Unknown")),
        organizer_id=str(raw.get("organizer_id", "org_default")),
        sport_type=str(raw.get("sport_type", "road_running")),
        distance_tier=str(raw.get("distance_tier", "Full 42k")),
        distance_km=float(raw.get("distance_km", 42.195)),
        elevation_gain_m=float(raw.get("elevation_gain_m", 120.0)),
        pb_qualifying_min=float(raw.get("pb_qualifying_min", 0.0)),
        reg_open_utc=str(raw["reg_open_utc"]),
        reg_close_utc=str(raw["reg_close_utc"]),
        historical_slot=int(raw.get("historical_slot", 1)),
        historical_propensity=float(raw.get("historical_propensity", 1.0)),
        prior_exposures=int(raw.get("prior_exposures", 0)),
        dismissed_count=int(raw.get("dismissed_count", 0)),
        tags=tuple(raw.get("tags", ())),
    )


def rules_from_dicts(raw_rules: Sequence[dict[str, Any]] | None) -> list[PriorityRule] | None:
    """Convert raw rule dicts to PriorityRule contracts."""
    if raw_rules is None:
        return None
    return [
        PriorityRule(
            rule_id=str(r["rule_id"]),
            target_key=str(r["target_key"]),
            priority=int(r["priority"]),
            action=str(r.get("action", "CAP")),
            cap_value=int(r["cap_value"]),
            reason=str(r.get("reason", "")),
        )
        for r in raw_rules
    ]


class MarathonRankingPipeline:
    """Coordinates scoring, cutoff urgency, fatigue debiasing, tier spread, versioning, and audit logs."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        initial_policy = load_policy_config(config_path)
        self.store = RaceSQLiteStore(db_path=db_path, initial_policy=initial_policy)
        self.pace_service = PaceUtilityService(
            default_temperature=float(initial_policy.get("calibration_temperature", 1.25)),
            ood_energy_threshold=float(initial_policy.get("ood_energy_threshold", -1.2)),
        )
        self.cutoff_service = LotteryCutoffService(store=self.store)
        self.spread_service = DistanceTierSpreadService(store=self.store)
        self.cap_service = OrganizerCapService(store=self.store)
        self.fatigue_service = RunnerFatigueService(store=self.store)
        self.log_service = MarathonRerankLogService(store=self.store)
        self.leaderboard_service = RaceLeaderboardService(store=self.store)
        # scope_key -> exact sample inputs, enabling on-demand single-board recompute after rollback.
        self._board_inputs: dict[str, tuple[Any, ...]] = {}
        self.versioner_service = RaceRankVersionerService(
            store=self.store,
            cutoff_service=self.cutoff_service,
            spread_service=self.spread_service,
            cap_service=self.cap_service,
            log_service=self.log_service,
            leaderboard_service=self.leaderboard_service,
        )

    def rank_races(
        self,
        runner: RunnerProfile,
        candidates: Sequence[RaceCandidate],
        now_utc: str,
        top_k: int = 8,
        rules: Sequence[PriorityRule] | None = None,
        relevance_map: dict[str, float] | None = None,
        run_id: str | None = None,
        pinned_snapshot: PolicySnapshot | None = None,
    ) -> dict[str, Any]:
        """Execute full ranking and diversification pipeline for a runner and candidate set.

        When ``pinned_snapshot`` is None the active policy edition is captured *once* up front;
        every downstream stage (pace calibration, cutoff urgency, fatigue fusion, tier spread,
        quotas) then reads that immutable snapshot, so a publish/rollback landing mid-computation
        cannot mix parameters or stamps across editions.
        """
        snapshot = pinned_snapshot or snapshot_from_active(self.store)
        edition_id, config_hash = snapshot.stamp()
        actual_run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"

        pace_results = self.pace_service.score_batch(runner, candidates, pinned_snapshot=snapshot)
        pace_by_id = {res.race_id: res for res in pace_results}

        in_dist_cands = [c for c in candidates if not pace_by_id[c.race_id].ood_rejected]
        ood_rejected = [pace_by_id[c.race_id].to_dict() for c in candidates if pace_by_id[c.race_id].ood_rejected]

        windows = [
            RegistrationWindowInput(
                race_id=c.race_id,
                reg_open_utc=c.reg_open_utc,
                reg_close_utc=c.reg_close_utc,
            )
            for c in in_dist_cands
        ]
        cutoff_results = self.cutoff_service.score_cutoffs(
            windows, now_utc=now_utc, pinned_snapshot=snapshot
        )
        cutoff_by_id = {res.race_id: res for res in cutoff_results}

        open_cands = [
            c
            for c in in_dist_cands
            if cutoff_by_id[c.race_id].window_status == WindowStatus.OPEN
        ]
        closed_or_upcoming = [
            cutoff_by_id[c.race_id].to_dict()
            for c in in_dist_cands
            if cutoff_by_id[c.race_id].window_status != WindowStatus.OPEN
        ]

        quota_plan = self.cap_service.allocate_tier_quotas(
            total_slots=top_k, rules=rules, pinned_snapshot=snapshot
        )
        org_caps, _ = self.cap_service.resolve_organizer_caps(rules=rules)

        fusion_inputs = [
            FatigueFusionInput(
                race_id=c.race_id,
                utility_score=pace_by_id[c.race_id].calibrated_prob,
                urgency_score=cutoff_by_id[c.race_id].normalized_urgency,
                historical_slot=c.historical_slot,
                propensity_override=c.historical_propensity,
                prior_exposures=c.prior_exposures,
                dismissed_count=c.dismissed_count,
            )
            for c in open_cands
        ]
        debiased_results = self.fatigue_service.fuse_and_penalize(fusion_inputs, pinned_snapshot=snapshot)
        debiased_by_id = {res.race_id: res for res in debiased_results}

        spread_inputs: list[RerankCandidateInput] = []
        feat_vecs_by_id: dict[str, tuple[float, ...]] = {}
        cand_by_id = {c.race_id: c for c in open_cands}

        for cand in open_cands:
            pace_r = pace_by_id[cand.race_id]
            cut_r = cutoff_by_id[cand.race_id]
            deb_r = debiased_by_id[cand.race_id]
            vec = (
                cand.distance_km / 50.0,
                cand.elevation_gain_m / 2000.0,
                pace_r.pb_qual_prob,
                cut_r.normalized_urgency,
            )
            feat_vecs_by_id[cand.race_id] = vec
            spread_inputs.append(
                RerankCandidateInput(
                    race_id=cand.race_id,
                    distance_tier=cand.distance_tier,
                    organizer_id=cand.organizer_id,
                    city=cand.city,
                    base_score=deb_r.fused_score,
                    feature_vec=vec,
                )
            )

        diversified = self.spread_service.rerank(
            candidates=spread_inputs,
            top_k=top_k,
            tier_quotas=quota_plan.allocated,
            organizer_caps=org_caps,
            pinned_snapshot=snapshot,
        )

        # Hard invariant: every stage result must carry the same policy stamp as the snapshot.
        stage_stamps = {
            *(r.policy_version for r in cutoff_results),
            *(item.policy_version for item in diversified),
            quota_plan.policy_version,
        }
        expected_label = snapshot.stamp_label()
        if stage_stamps and stage_stamps != {expected_label}:
            raise ValueError(
                f"Mixed policy editions inside one ranking run: {sorted(stage_stamps)} "
                f"expected only {expected_label}"
            )

        ranked_ids = [item.race_id for item in diversified]
        ranked_vecs = [feat_vecs_by_id[rid] for rid in ranked_ids]
        ranked_tiers = [item.distance_tier for item in diversified]
        rel_map = relevance_map if relevance_map is not None else {
            rid: max(0.0, 3.0 * pace_by_id[rid].calibrated_prob + cutoff_by_id[rid].normalized_urgency)
            for rid in ranked_ids
        }
        metrics = self.log_service.evaluate_single(
            ranked_ids=ranked_ids,
            relevance_map=rel_map,
            feature_vectors=ranked_vecs,
            tiers=ranked_tiers,
            k=top_k,
        )
        audit_entry = self.log_service.record_rerank_run(
            run_id=actual_run_id,
            runner_id=runner.runner_id,
            edition_id=edition_id,
            config_hash=config_hash,
            input_count=len(candidates),
            output_count=len(diversified),
            ood_rejected_count=len(ood_rejected),
            closed_cutoff_count=len(closed_or_upcoming),
            metrics=metrics,
            ranked_race_ids=ranked_ids,
        )

        ranked_slate = []
        board_rows: list[BoardScoreRecord] = []
        for item in diversified:
            cand = cand_by_id[item.race_id]
            ranked_slate.append(
                {
                    "rank": item.rank_position,
                    "race_id": cand.race_id,
                    "title": cand.title,
                    "city": cand.city,
                    "organizer_id": cand.organizer_id,
                    "distance_tier": cand.distance_tier,
                    "distance_km": cand.distance_km,
                    "mmr_score": round(item.mmr_score, 6),
                    "fused_score": round(debiased_by_id[cand.race_id].fused_score, 6),
                    "calibrated_prob": round(pace_by_id[cand.race_id].calibrated_prob, 6),
                    "pb_qual_prob": round(pace_by_id[cand.race_id].pb_qual_prob, 6),
                    "remaining_hours": round(cutoff_by_id[cand.race_id].remaining_hours, 2),
                    "urgency_boost": round(cutoff_by_id[cand.race_id].urgency_boost, 6),
                    "ips_weight": round(debiased_by_id[cand.race_id].ips_weight, 4),
                    "fatigue_penalty": round(debiased_by_id[cand.race_id].fatigue_penalty, 4),
                    "policy_edition": edition_id,
                    "config_hash": config_hash,
                }
            )
            board_rows.append(
                BoardScoreRecord(
                    board_id="",  # filled in build_race_board once the id is minted
                    rank_position=item.rank_position,
                    race_id=cand.race_id,
                    distance_tier=cand.distance_tier,
                    pace_score=float(pace_by_id[cand.race_id].calibrated_prob),
                    urgency_score=float(cutoff_by_id[cand.race_id].normalized_urgency),
                    fatigue_score=float(debiased_by_id[cand.race_id].fatigue_penalty),
                    fused_score=float(debiased_by_id[cand.race_id].fused_score),
                    policy_edition=edition_id,
                    config_hash=config_hash,
                )
            )
        assert_board_pins_single_edition(board_rows, snapshot)

        return {
            "run_id": actual_run_id,
            "audit_entry_id": audit_entry.entry_id,
            "policy_edition": edition_id,
            "config_hash": config_hash,
            "ranked_races": ranked_slate,
            "board_rows": [row.to_dict() for row in board_rows],
            "tier_quotas": quota_plan.to_dict(),
            "filtered_ood": ood_rejected,
            "filtered_windows": closed_or_upcoming,
            "metrics": metrics.to_dict(),
        }

    # ------------------------------------------------------------------
    # Policy-pinned race leaderboards (registration recommendation entry)
    # ------------------------------------------------------------------

    def build_race_board(
        self,
        runner: RunnerProfile,
        candidates: Sequence[RaceCandidate],
        now_utc: str,
        top_k: int = 8,
        rules: Sequence[PriorityRule] | None = None,
        relevance_map: dict[str, float] | None = None,
        scope_key: str | None = None,
        pinned_edition_id: str | None = None,
    ) -> dict[str, Any]:
        """Open a board, run the fully pinned pipeline against one edition, and persist it."""
        snapshot = (
            snapshot_from_edition(self.store, pinned_edition_id)
            if pinned_edition_id is not None
            else snapshot_from_active(self.store)
        )
        scope = scope_key or f"runner:{runner.runner_id}"
        fingerprint = compute_sample_fingerprint(
            runner=runner.__dict__,
            candidates=[c.__dict__ for c in candidates],
            now_utc=now_utc,
            top_k=top_k,
        )
        # Remember the exact sample so a later on-demand recompute uses an identical input.
        self._board_inputs[scope] = (runner, list(candidates), now_utc, top_k, rules, relevance_map)

        board_id = self.leaderboard_service.open_board(scope, snapshot, fingerprint)
        result = self.rank_races(
            runner=runner,
            candidates=candidates,
            now_utc=now_utc,
            top_k=top_k,
            rules=rules,
            relevance_map=relevance_map,
            pinned_snapshot=snapshot,
        )
        rows = [
            BoardScoreRecord(
                board_id=board_id,
                rank_position=int(r["rank_position"]),
                race_id=str(r["race_id"]),
                distance_tier=str(r["distance_tier"]),
                pace_score=float(r["pace_score"]),
                urgency_score=float(r["urgency_score"]),
                fatigue_score=float(r["fatigue_score"]),
                fused_score=float(r["fused_score"]),
                policy_edition=snapshot.edition_id,
                config_hash=snapshot.config_hash,
            )
            for r in result["board_rows"]
        ]
        board = self.leaderboard_service.finalize_board(board_id, rows)
        return {
            "board": board.to_dict(),
            "run_id": result["run_id"],
            "metrics": result["metrics"],
            "sample_fingerprint": fingerprint,
        }

    def request_race_board(self, board_id: str) -> dict[str, Any]:
        """Deliver a board under rollback-adjudication rules, recomputing only when no fallback exists."""
        def _recompute(scope_key: str, _fingerprint: str):
            cached = self._board_inputs.get(scope_key)
            if cached is None:
                return None
            runner, cand_list, now_utc, top_k, rules, relevance_map = cached
            out = self.build_race_board(
                runner=runner,
                candidates=cand_list,
                now_utc=now_utc,
                top_k=top_k,
                rules=rules,
                relevance_map=relevance_map,
                scope_key=scope_key,
            )
            return self.leaderboard_service.get_board(out["board"]["board_id"])

        return self.leaderboard_service.request_board(board_id, recompute_callback=_recompute)

    def list_race_boards(
        self,
        scope_key: str | None = None,
        policy_edition: str | None = None,
        include_rows: bool = True,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List boards; each board and row exposes the exact policy edition that produced it."""
        return [
            board.to_dict(include_rows=include_rows)
            for board in self.leaderboard_service.list_boards(
                scope_key=scope_key,
                policy_edition=policy_edition,
                include_rows=include_rows,
                limit=limit,
            )
        ]

    def get_race_board(self, board_id: str) -> dict[str, Any] | None:
        board = self.leaderboard_service.get_board(board_id)
        return board.to_dict() if board is not None else None

    def publish_policy_edition(
        self,
        edition_id: str,
        updates: dict[str, Any],
        base_edition_id: str | None = None,
    ) -> dict[str, Any]:
        """Publish a new policy edition and return cross-module invalidation receipt."""
        res = self.versioner_service.publish_policy(
            edition_id=edition_id,
            policy_updates=updates,
            base_edition_id=base_edition_id,
        )
        return res.to_dict()

    def rollback_policy_edition(self, target_edition_id: str) -> dict[str, Any]:
        """Roll back to an earlier policy edition and propagate invalidation."""
        res = self.versioner_service.rollback_policy(target_edition_id=target_edition_id)
        return res.to_dict()

    def run_sample_file(self, sample_path: str | Path, top_k: int = 8) -> dict[str, Any]:
        """Execute pipeline over a JSON sample dataset file."""
        payload = json.loads(Path(sample_path).read_text(encoding="utf-8"))
        runner = runner_from_dict(payload["runner"])
        candidates = [candidate_from_dict(c) for c in payload.get("candidates", [])]
        rules = rules_from_dicts(payload.get("rules"))
        return self.rank_races(
            runner=runner,
            candidates=candidates,
            now_utc=str(payload["now_utc"]),
            top_k=int(payload.get("top_k", top_k)),
            rules=rules,
            relevance_map=payload.get("relevance_map"),
        )
