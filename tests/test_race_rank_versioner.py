"""Independent DAG validation, policy WAL, and invalidation tests for race_rank_versioner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from marathon_race_rank.core import RaceSQLiteStore
from marathon_race_rank.distance_tier_spread import (
    DistanceTierSpreadService,
    RerankCandidateInput,
)
from marathon_race_rank.lottery_cutoff_decay import (
    LotteryCutoffService,
    RegistrationWindowInput,
)
from marathon_race_rank.marathon_rerank_log import MarathonRerankLogService
from marathon_race_rank.organizer_cap_window import OrganizerCapService
from marathon_race_rank.race_rank_versioner import (
    RaceRankVersionerService,
    StageDependency,
)
from marathon_race_rank.race_rank_versioner.policy_wal import (
    DEFAULT_RANKING_DAG,
    validate_stage_dag,
)


def _build_versioner(tmp_dir: str) -> tuple[
    RaceSQLiteStore,
    LotteryCutoffService,
    DistanceTierSpreadService,
    OrganizerCapService,
    MarathonRerankLogService,
    RaceRankVersionerService,
]:
    store = RaceSQLiteStore(
        db_path=Path(tmp_dir) / "versioner.sqlite3",
        initial_policy={
            "edition_id": "ed-v1",
            "cutoff_half_life_hours": 48.0,
            "cutoff_max_boost": 2.5,
            "mmr_lambda": 0.68,
            "sliding_window_size": 4,
            "max_per_tier_in_window": 2,
            "tier_weights": {"Full 42k": 0.35, "Half 21k": 0.35, "10k": 0.15, "Trail 50k": 0.15},
            "tier_caps": {"Full 42k": 6, "Half 21k": 6, "10k": 4, "Trail 50k": 4},
        },
    )
    cutoff_svc = LotteryCutoffService(store=store)
    spread_svc = DistanceTierSpreadService(store=store)
    cap_svc = OrganizerCapService(store=store)
    log_svc = MarathonRerankLogService(store=store)
    ver_svc = RaceRankVersionerService(store, cutoff_svc, spread_svc, cap_svc, log_svc)
    return store, cutoff_svc, spread_svc, cap_svc, log_svc, ver_svc


class TestRaceRankVersioner(unittest.TestCase):
    def test_stage_dag_cycle_detection_rejects_cycle(self) -> None:
        """Cyclic stage dependencies raise explicit ValueError naming the cycle."""
        cyclic = [
            StageDependency("stage_a", ("stage_c",)),
            StageDependency("stage_b", ("stage_a",)),
            StageDependency("stage_c", ("stage_b",)),
        ]
        with self.assertRaises(ValueError) as ctx:
            validate_stage_dag(cyclic)
        self.assertIn("Cyclic stage dependency", str(ctx.exception))
        self.assertIn("stage_a", str(ctx.exception))

    def test_default_ranking_dag_topological_order(self) -> None:
        """Default 6-stage ranking DAG produces valid deterministic topological order."""
        order = validate_stage_dag(DEFAULT_RANKING_DAG)
        self.assertEqual(len(order), 6)
        self.assertLess(order.index("pace_utility_scorer"), order.index("runner_fatigue_guard"))
        self.assertLess(order.index("runner_fatigue_guard"), order.index("distance_tier_spread"))
        self.assertLess(order.index("distance_tier_spread"), order.index("marathon_rerank_log"))

    def test_publish_invalidates_all_three_downstream_modules(self) -> None:
        """Publishing policy updates invalidates cutoff, spread, and cap caches and logs event."""
        with tempfile.TemporaryDirectory() as tmp:
            store, cutoff_svc, spread_svc, cap_svc, log_svc, ver_svc = _build_versioner(tmp)

            # Warm caches in all 3 downstream modules.
            win = [RegistrationWindowInput("r1", "2026-03-01T00:00:00Z", "2026-03-11T10:00:00Z")]
            c1 = cutoff_svc.score_cutoffs(win, now_utc="2026-03-10T10:00:00Z")[0]
            s1 = spread_svc.rerank([RerankCandidateInput("r1", "Full 42k", "o1", "SH", 0.9, (1.0, 0.0))], top_k=1)
            q1 = cap_svc.allocate_tier_quotas(total_slots=8)

            receipt = ver_svc.publish_policy(
                edition_id="ed-v2",
                policy_updates={
                    "cutoff_half_life_hours": 12.0,
                    "mmr_lambda": 0.45,
                    "tier_weights": {"Full 42k": 0.60, "Half 21k": 0.20, "10k": 0.10, "Trail 50k": 0.10},
                },
            )
            self.assertEqual(
                set(receipt.invalidated_modules),
                {"lottery_cutoff_decay", "distance_tier_spread", "organizer_cap_window"},
            )
            self.assertEqual(store.get_cache_epoch("lottery_cutoff_decay"), ("ed-v2", receipt.config_hash))
            self.assertEqual(store.get_cache_epoch("distance_tier_spread"), ("ed-v2", receipt.config_hash))
            self.assertEqual(store.get_cache_epoch("organizer_cap_window"), ("ed-v2", receipt.config_hash))

            c2 = cutoff_svc.score_cutoffs(win, now_utc="2026-03-10T10:00:00Z")[0]
            s2 = spread_svc.rerank([RerankCandidateInput("r1", "Full 42k", "o1", "SH", 0.9, (1.0, 0.0))], top_k=1)
            q2 = cap_svc.allocate_tier_quotas(total_slots=8)

            self.assertFalse(c2.cache_hit)
            self.assertNotEqual(c1.urgency_boost, c2.urgency_boost)
            self.assertNotEqual(s1[0].policy_version, s2[0].policy_version)
            self.assertNotEqual(q1.allocated["Full 42k"], q2.allocated["Full 42k"])

            events = log_svc.list_version_events()
            self.assertEqual(events[0]["event_type"], "POLICY_PUBLISH")
            self.assertEqual(events[0]["edition_id"], "ed-v2")

    def test_rollback_restores_prior_edition_and_hashes(self) -> None:
        """Rolling back to ed-v1 restores exact config_hash and invalidates downstream caches."""
        with tempfile.TemporaryDirectory() as tmp:
            store, cutoff_svc, _, _, log_svc, ver_svc = _build_versioner(tmp)
            v1_hash = store.get_active_policy()["config_hash"]
            ver_svc.publish_policy("ed-v2", {"cutoff_half_life_hours": 10.0})
            rb = ver_svc.rollback_policy("ed-v1")
            self.assertEqual(rb.edition_id, "ed-v1")
            self.assertEqual(rb.config_hash, v1_hash)
            self.assertEqual(cutoff_svc.policy.half_life_hours, 48.0)
            self.assertEqual(log_svc.list_version_events()[0]["event_type"], "POLICY_ROLLBACK")

    def test_rollback_unknown_edition_raises_key_error(self) -> None:
        """Rolling back to an unknown edition fails loudly with KeyError."""
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, _, _, ver_svc = _build_versioner(tmp)
            with self.assertRaises(KeyError):
                ver_svc.rollback_policy("ed-nonexistent")

    def test_config_hash_deterministic_across_dict_key_orders(self) -> None:
        """Canonical config hashing produces identical config_hash regardless of key insertion order."""
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, _, _, ver_svc = _build_versioner(tmp)
            r1 = ver_svc.publish_policy("ed-det-a", {"mmr_lambda": 0.55, "cutoff_max_boost": 3.0})
            r2 = ver_svc.publish_policy("ed-det-a", {"cutoff_max_boost": 3.0, "mmr_lambda": 0.55})
            self.assertEqual(r1.config_hash, r2.config_hash)
