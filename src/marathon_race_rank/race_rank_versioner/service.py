"""Policy versioning WAL service with OCC publish, cache propagation, and rollback adjudication."""

from __future__ import annotations

from typing import Any, Sequence

from marathon_race_rank.core import PolicyConflictError, RaceSQLiteStore
from marathon_race_rank.distance_tier_spread.contracts import DiversificationConfig
from marathon_race_rank.distance_tier_spread.service import DistanceTierSpreadService
from marathon_race_rank.lottery_cutoff_decay.contracts import CutoffPolicy
from marathon_race_rank.lottery_cutoff_decay.service import LotteryCutoffService
from marathon_race_rank.marathon_rerank_log.service import MarathonRerankLogService
from marathon_race_rank.organizer_cap_window.service import OrganizerCapService
from marathon_race_rank.race_leaderboard.service import RaceLeaderboardService
from marathon_race_rank.race_rank_versioner.contracts import (
    StageDependency,
    VersionPublishResult,
)
from marathon_race_rank.race_rank_versioner.policy_wal import (
    DEFAULT_RANKING_DAG,
    validate_stage_dag,
)


class RaceRankVersionerService:
    """Publishes policy editions and propagates cache invalidation to downstream rankers."""

    def __init__(
        self,
        store: RaceSQLiteStore,
        cutoff_service: LotteryCutoffService,
        spread_service: DistanceTierSpreadService,
        cap_service: OrganizerCapService,
        log_service: MarathonRerankLogService,
        leaderboard_service: RaceLeaderboardService | None = None,
    ) -> None:
        self.store = store
        self.cutoff_service = cutoff_service
        self.spread_service = spread_service
        self.cap_service = cap_service
        self.log_service = log_service
        self.leaderboard_service = leaderboard_service

    def _propagate_invalidation(
        self,
        edition_id: str,
        config_hash: str,
        payload: dict[str, Any],
    ) -> tuple[str, ...]:
        """Invalidate downstream module caches whenever policy edition or weights change."""
        cutoff_policy = CutoffPolicy(
            half_life_hours=float(payload.get("cutoff_half_life_hours", 48.0)),
            max_boost=float(payload.get("cutoff_max_boost", 2.5)),
            surge_threshold_hours=float(payload.get("cutoff_surge_threshold_hours", 24.0)),
            surge_multiplier=float(payload.get("cutoff_surge_multiplier", 1.35)),
        )
        self.cutoff_service.invalidate_cache(edition_id, config_hash, new_policy=cutoff_policy)

        div_config = DiversificationConfig(
            window_size=int(payload.get("sliding_window_size", 4)),
            max_per_tier_in_window=int(payload.get("max_per_tier_in_window", 2)),
            mmr_lambda=float(payload.get("mmr_lambda", 0.68)),
        )
        self.spread_service.invalidate_cache(edition_id, config_hash, new_config=div_config)

        tier_weights = {str(k): float(v) for k, v in payload.get("tier_weights", {}).items()}
        tier_caps = {str(k): int(v) for k, v in payload.get("tier_caps", {}).items()}
        self.cap_service.invalidate_cache(
            edition_id,
            config_hash,
            tier_weights=tier_weights or None,
            tier_caps=tier_caps or None,
        )
        return (
            "lottery_cutoff_decay",
            "distance_tier_spread",
            "organizer_cap_window",
        )

    def publish_policy(
        self,
        edition_id: str,
        policy_updates: dict[str, Any],
        stage_dag: Sequence[StageDependency] | None = None,
        base_edition_id: str | None = None,
        max_rebase_attempts: int = 8,
    ) -> VersionPublishResult:
        """Validate DAG and commit a new edition with optimistic concurrency control.

        Two publishes racing off the same base edition serialize inside the SQLite write
        transaction. The loser receives :class:`PolicyConflictError`, rebases its updates onto
        the winner's now-active edition, and retries, so the edition that takes effect last never
        drops a change the other concurrent publish had already accepted. Both callers still get a
        successful receipt; the losing caller's receipt is flagged ``conflict_rebased`` and names
        the concurrent edition it rebased onto.
        """
        dag_order = validate_stage_dag(stage_dag or DEFAULT_RANKING_DAG)

        base = self.store.get_active_policy()
        if base is None:
            raise ValueError("No active policy edition; seed the initial policy before publishing.")
        expected_base = base_edition_id or str(base["edition_id"])

        attempts = 0
        rebased = False
        concurrent_edition: str | None = None
        while True:
            attempts += 1
            current = self.store.get_active_policy()
            current_edition = str(current["edition_id"])
            merged = dict(current["payload"])
            merged.update(policy_updates)
            merged["edition_id"] = edition_id
            try:
                saved_edition, config_hash, previous_edition = self.store.save_policy_edition_if_active(
                    edition_id=edition_id,
                    payload=merged,
                    expected_active_edition=current_edition,
                )
                break
            except PolicyConflictError as exc:
                if attempts > max_rebase_attempts:
                    raise
                # Another publish committed first: remember it and rebase our updates on top.
                rebased = True
                concurrent_edition = exc.actual_edition_id
                continue

        invalidated = self._propagate_invalidation(saved_edition, config_hash, merged)
        event_id = self.log_service.log_policy_transition(
            event_type="POLICY_PUBLISH",
            edition_id=saved_edition,
            config_hash=config_hash,
            detail={
                "previous_edition_id": previous_edition,
                "declared_base_edition_id": expected_base,
                "conflict_rebased": rebased,
                "concurrent_edition_id": concurrent_edition,
                "invalidated_modules": list(invalidated),
                "dag_order": dag_order,
                "updates": policy_updates,
            },
        )
        return VersionPublishResult(
            edition_id=saved_edition,
            config_hash=config_hash,
            previous_edition_id=previous_edition,
            invalidated_modules=invalidated,
            dag_order=tuple(dag_order),
            audit_event_id=event_id,
            conflict_rebased=rebased,
            base_edition_id=expected_base,
            concurrent_edition_id=concurrent_edition,
        )

    def rollback_policy(self, target_edition_id: str) -> VersionPublishResult:
        """Emergency rollback: restore a prior edition, invalidate the bad edition, adjudicate boards.

        The edition active before the rollback is marked invalid. Every leaderboard pinned to an
        invalidated edition is quarantined (never auto-served); the leaderboard service rules how
        in-flight and published boards are delivered without a bulk recompute.
        """
        dag_order = validate_stage_dag(DEFAULT_RANKING_DAG)
        prev = self.store.get_active_policy()
        prev_edition = str(prev["edition_id"]) if prev else None

        # Boards pinned to the about-to-be-invalidated edition(s).
        affected_editions = set(self.store.list_board_editions())

        restored = self.store.activate_policy_edition(target_edition_id)
        if prev_edition is not None and prev_edition != target_edition_id:
            self.store.set_edition_validity(prev_edition, is_valid=False)
        edition_id = str(restored["edition_id"])
        config_hash = str(restored["config_hash"])
        payload = restored["payload"]
        invalidated = self._propagate_invalidation(edition_id, config_hash, payload)

        invalidated_editions = sorted(e for e in affected_editions if not self.store.is_edition_valid(e))
        adjudication: dict[str, Any] | None = None
        if self.leaderboard_service is not None and invalidated_editions:
            adjudication = self.leaderboard_service.adjudicate_rollback(invalidated_editions)

        event_id = self.log_service.log_policy_transition(
            event_type="POLICY_ROLLBACK",
            edition_id=edition_id,
            config_hash=config_hash,
            detail={
                "rolled_back_from": prev_edition,
                "invalidated_editions": invalidated_editions,
                "board_adjudication": adjudication,
                "invalidated_modules": list(invalidated),
                "dag_order": dag_order,
            },
        )
        return VersionPublishResult(
            edition_id=edition_id,
            config_hash=config_hash,
            previous_edition_id=prev_edition,
            invalidated_modules=invalidated,
            dag_order=tuple(dag_order),
            audit_event_id=event_id,
        )
