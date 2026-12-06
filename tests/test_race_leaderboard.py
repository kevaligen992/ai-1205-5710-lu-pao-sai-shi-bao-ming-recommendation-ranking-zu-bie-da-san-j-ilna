"""Regression tests for policy-pinned leaderboards, OCC publish, and rollback adjudication.

Covers the four delivery requirements:

1. Every leaderboard (and each score row) is traceable to the exact policy edition that built it.
2. Two concurrent successful publishes never lose one another's accepted changes (OCC + rebase).
3. A version switch landing mid-computation cannot mix editions: pace and fatigue use one snapshot.
4. Emergency rollback quarantines invalid-edition boards and rules delivery without bulk recompute,
   verified against the same race sample before and after rollback.
"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from marathon_race_rank.core import PolicyConflictError
from marathon_race_rank.pipeline import (
    MarathonRankingPipeline,
    candidate_from_dict,
    rules_from_dicts,
    runner_from_dict,
)
from marathon_race_rank.race_leaderboard import (
    BoardScoreRecord,
    BoardStatus,
    DeliveryVerdict,
    assert_board_pins_single_edition,
    snapshot_from_active,
)
from marathon_race_rank.server import create_app


SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


def _load_sample() -> dict:
    return json.loads((SAMPLE_DIR / "city_races_standard.json").read_text(encoding="utf-8"))


class TestLeaderboardEditionTraceability(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.pipe = MarathonRankingPipeline(db_path=Path(self.tmp.name) / "board.sqlite3")
        sample = _load_sample()
        self.runner = runner_from_dict(sample["runner"])
        self.candidates = [candidate_from_dict(c) for c in sample["candidates"]]
        self.rules = rules_from_dicts(sample.get("rules"))
        self.now_utc = str(sample["now_utc"])
        self.top_k = int(sample.get("top_k", 8))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_board_and_every_row_pin_one_policy_edition(self) -> None:
        """Each board and every score row expose the exact edition_id and config_hash used."""
        out = self.pipe.build_race_board(
            self.runner, self.candidates, self.now_utc, self.top_k,
            rules=self.rules, scope_key="scope-trace",
        )
        board = out["board"]
        active = self.pipe.store.get_active_policy()
        self.assertEqual(board["status"], BoardStatus.PUBLISHED)
        self.assertEqual(board["policy_edition"], active["edition_id"])
        self.assertEqual(board["config_hash"], active["config_hash"])
        self.assertGreater(len(board["rows"]), 0)
        for row in board["rows"]:
            self.assertEqual(row["policy_edition"], active["edition_id"])
            self.assertEqual(row["config_hash"], active["config_hash"])

    def test_boards_filterable_by_policy_edition(self) -> None:
        """Boards can be queried by the strategy edition that produced them."""
        self.pipe.build_race_board(
            self.runner, self.candidates, self.now_utc, self.top_k,
            rules=self.rules, scope_key="scope-filter",
        )
        self.pipe.publish_policy_edition("ed-v2", {"mmr_lambda": 0.5})
        self.pipe.build_race_board(
            self.runner, self.candidates, self.now_utc, self.top_k,
            rules=self.rules, scope_key="scope-filter",
        )
        v1_boards = self.pipe.list_race_boards(policy_edition="ed-2026-spring-v1")
        v2_boards = self.pipe.list_race_boards(policy_edition="ed-v2")
        self.assertTrue(all(b["policy_edition"] == "ed-2026-spring-v1" for b in v1_boards))
        self.assertTrue(all(b["policy_edition"] == "ed-v2" for b in v2_boards))
        self.assertEqual(len(v1_boards), 1)
        self.assertEqual(len(v2_boards), 1)

    def test_mixed_edition_invariant_guard_rejects_different_stamps(self) -> None:
        """A board whose rows carry different editions fails the single-edition invariant."""
        snapshot = snapshot_from_active(self.pipe.store)
        good = BoardScoreRecord(
            board_id="b", rank_position=1, race_id="r1", distance_tier="Full 42k",
            pace_score=1.0, urgency_score=0.5, fatigue_score=0.1, fused_score=1.0,
            policy_edition=snapshot.edition_id, config_hash=snapshot.config_hash,
        )
        foreign = BoardScoreRecord(
            board_id="b", rank_position=2, race_id="r2", distance_tier="10k",
            pace_score=1.0, urgency_score=0.5, fatigue_score=0.1, fused_score=1.0,
            policy_edition="ed-other", config_hash="deadbeefdeadbeef",
        )
        with self.assertRaises(ValueError):
            assert_board_pins_single_edition([good, foreign], snapshot)
        # Same-stamp rows pass.
        assert_board_pins_single_edition([good], snapshot)


class TestConcurrentPolicyPublish(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.pipe = MarathonRankingPipeline(db_path=Path(self.tmp.name) / "conc.sqlite3")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_concurrent_publishes_both_succeed_and_keep_both_changes(self) -> None:
        """Two racing publishes both return success; the last-effective edition keeps both updates.

        Whether the threads truly overlap (one rebases) or serialize (no conflict) is scheduler
        dependent; the invariant under either scheduling is that both accepted changes survive.
        """
        base_edition = self.pipe.store.get_active_policy()["edition_id"]
        receipts: dict[str, dict] = {}
        barrier = threading.Barrier(2)

        def publish(name: str, edition_id: str, updates: dict) -> None:
            barrier.wait()  # maximize the chance both commits race for the write lock
            receipts[name] = self.pipe.publish_policy_edition(
                edition_id, updates, base_edition_id=base_edition
            )

        t1 = threading.Thread(
            target=publish, args=("a", "ed-race-a", {"cutoff_half_life_hours": 9.0})
        )
        t2 = threading.Thread(
            target=publish, args=("b", "ed-race-b", {"mmr_lambda": 0.42})
        )
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(len(receipts), 2)
        # Both publishes report a successful receipt.
        self.assertEqual({r["edition_id"] for r in receipts.values()}, {"ed-race-a", "ed-race-b"})
        # If a conflict was observed, exactly one receipt records the automatic rebase.
        rebased = [r for r in receipts.values() if r["conflict_rebased"]]
        self.assertLessEqual(len(rebased), 1)
        if rebased:
            self.assertIn(rebased[0]["concurrent_edition_id"], {"ed-race-a", "ed-race-b"})

        active = self.pipe.store.get_active_policy()
        # The edition that takes effect last retains BOTH accepted changes.
        self.assertEqual(active["payload"]["cutoff_half_life_hours"], 9.0)
        self.assertEqual(active["payload"]["mmr_lambda"], 0.42)
        # Both editions are retained in the WAL.
        stored = {e["edition_id"] for e in self.pipe.store.list_policy_editions()}
        self.assertIn("ed-race-a", stored)
        self.assertIn("ed-race-b", stored)

    def test_store_occ_raises_conflict_on_stale_base(self) -> None:
        """The conditional commit rejects a stale base rather than overwriting blindly."""
        with self.assertRaises(PolicyConflictError):
            self.pipe.store.save_policy_edition_if_active(
                edition_id="ed-stale",
                payload={"edition_id": "ed-stale", "mmr_lambda": 0.1},
                expected_active_edition="ed-does-not-exist",
            )

    def test_publish_rebase_loop_deterministically_keeps_concurrent_change(self) -> None:
        """Force an OCC conflict between the active-read and the commit; rebase must preserve both."""
        versioner = self.pipe.versioner_service
        real_conditional = self.pipe.store.save_policy_edition_if_active
        real_active = self.pipe.store.get_active_policy
        calls = {"n": 0}

        def flaky_conditional(edition_id, payload, expected_active_edition):
            calls["n"] += 1
            if calls["n"] == 1:
                # Simulate a concurrent publisher winning the write lock on the first attempt.
                self.pipe.publish_policy_edition("ed-winner", {"mmr_lambda": 0.42})
                return real_conditional(edition_id, payload, expected_active_edition)
            return real_conditional(edition_id, payload, expected_active_edition)

        self.pipe.store.save_policy_edition_if_active = flaky_conditional  # type: ignore[method-assign]
        try:
            receipt = versioner.publish_policy(
                "ed-loser", {"cutoff_half_life_hours": 9.0},
                base_edition_id=real_active()["edition_id"],
            )
        finally:
            self.pipe.store.save_policy_edition_if_active = real_conditional  # type: ignore[method-assign]

        self.assertTrue(receipt.conflict_rebased)
        self.assertEqual(receipt.concurrent_edition_id, "ed-winner")
        active = self.pipe.store.get_active_policy()
        self.assertEqual(active["edition_id"], "ed-loser")
        # Rebased loser keeps the winner's mmr change AND its own half-life change.
        self.assertEqual(active["payload"]["mmr_lambda"], 0.42)
        self.assertEqual(active["payload"]["cutoff_half_life_hours"], 9.0)


class TestPinnedSnapshotConsistency(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.pipe = MarathonRankingPipeline(db_path=Path(self.tmp.name) / "pin.sqlite3")
        sample = _load_sample()
        self.runner = runner_from_dict(sample["runner"])
        self.candidates = [candidate_from_dict(c) for c in sample["candidates"]]
        self.rules = rules_from_dicts(sample.get("rules"))
        self.now_utc = str(sample["now_utc"])
        self.top_k = int(sample.get("top_k", 8))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_version_switch_mid_computation_keeps_one_edition(self) -> None:
        """Publishing a new edition while a pinned run is in flight cannot change its stamps."""
        snapshot = snapshot_from_active(self.pipe.store)
        # A new edition becomes active after the snapshot was captured.
        self.pipe.publish_policy_edition("ed-mid", {"mmr_lambda": 0.33, "cutoff_half_life_hours": 6.0})
        result = self.pipe.rank_races(
            self.runner, self.candidates, self.now_utc, self.top_k,
            rules=self.rules, pinned_snapshot=snapshot,
        )
        # The run still reports the pinned edition, not the newly active one.
        self.assertEqual(result["policy_edition"], snapshot.edition_id)
        self.assertEqual(result["config_hash"], snapshot.config_hash)
        self.assertNotEqual(result["policy_edition"], "ed-mid")
        stamps = {(r["policy_edition"], r["config_hash"]) for r in result["board_rows"]}
        self.assertEqual(stamps, {snapshot.stamp()})
        # Slate rows carry the pinned edition/hash as separate fields too.
        self.assertTrue(all(
            (r["policy_edition"], r["config_hash"]) == snapshot.stamp()
            for r in result["ranked_races"]
        ))

    def test_pace_and_fatigue_scores_share_same_edition_after_switch(self) -> None:
        """Pace and fatigue score rows are stamped with the identical edition under a concurrent switch."""
        snapshot = snapshot_from_active(self.pipe.store)
        self.pipe.publish_policy_edition("ed-switch", {"fusion_weights": {"utility": 0.7, "urgency": 0.2, "fatigue": -0.1}})
        out = self.pipe.build_race_board(
            self.runner, self.candidates, self.now_utc, self.top_k,
            rules=self.rules, scope_key="scope-pin", pinned_edition_id=snapshot.edition_id,
        )
        board = out["board"]
        row_stamps = {(r["policy_edition"], r["config_hash"]) for r in board["rows"]}
        self.assertEqual(row_stamps, {snapshot.stamp()})

    def test_different_editions_produce_different_board_hashes(self) -> None:
        """Boards built under different editions carry distinct config hashes."""
        first = self.pipe.build_race_board(
            self.runner, self.candidates, self.now_utc, self.top_k,
            rules=self.rules, scope_key="scope-hash",
        )
        self.pipe.publish_policy_edition("ed-hash", {"mmr_lambda": 0.25})
        second = self.pipe.build_race_board(
            self.runner, self.candidates, self.now_utc, self.top_k,
            rules=self.rules, scope_key="scope-hash",
        )
        self.assertNotEqual(first["board"]["config_hash"], second["board"]["config_hash"])
        self.assertEqual(second["board"]["policy_edition"], "ed-hash")


class TestRollbackAdjudication(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.pipe = MarathonRankingPipeline(db_path=Path(self.tmp.name) / "rb.sqlite3")
        sample = _load_sample()
        self.sample = sample
        self.runner = runner_from_dict(sample["runner"])
        self.candidates = [candidate_from_dict(c) for c in sample["candidates"]]
        self.rules = rules_from_dicts(sample.get("rules"))
        self.now_utc = str(sample["now_utc"])
        self.top_k = int(sample.get("top_k", 8))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _build(self, scope: str, edition: str | None = None) -> dict:
        return self.pipe.build_race_board(
            self.runner, self.candidates, self.now_utc, self.top_k,
            rules=self.rules, scope_key=scope, pinned_edition_id=edition,
        )

    def test_invalid_edition_board_is_quarantined_and_never_served(self) -> None:
        """A board under the rolled-back bad edition is quarantined; the good board is served."""
        good = self._build("scope-rb")
        good_id = good["board"]["board_id"]
        self.pipe.publish_policy_edition("ed-bad", {"mmr_lambda": 0.2})
        bad = self._build("scope-rb")
        bad_id = bad["board"]["board_id"]

        self.pipe.rollback_policy_edition("ed-2026-spring-v1")

        bad_fresh = self.pipe.get_race_board(bad_id)
        self.assertEqual(bad_fresh["status"], BoardStatus.QUARANTINED)
        self.assertFalse(bad_fresh["edition_valid"])

        verdict = self.pipe.request_race_board(bad_id)
        self.assertEqual(verdict["verdict"], DeliveryVerdict.FALLBACK_LAST_GOOD)
        self.assertEqual(verdict["served_board"]["board_id"], good_id)
        self.assertEqual(verdict["served_board"]["policy_edition"], "ed-2026-spring-v1")

    def test_in_flight_board_open_at_rollback_is_poisoned_when_finalized(self) -> None:
        """A board already computing on the bad edition finishes but is quarantined, not shipped."""
        self._build("scope-inflight")  # valid fallback
        self.pipe.publish_policy_edition("ed-bad2", {"mmr_lambda": 0.2})
        snapshot = snapshot_from_active(self.pipe.store)
        board_id = self.pipe.leaderboard_service.open_board("scope-inflight", snapshot, "fp-x")

        ruling = self.pipe.rollback_policy_edition("ed-2026-spring-v1")
        self.assertEqual(ruling["edition_id"], "ed-2026-spring-v1")

        # Finish the pinned (now invalid) computation.
        result = self.pipe.rank_races(
            self.runner, self.candidates, self.now_utc, self.top_k,
            rules=self.rules, pinned_snapshot=snapshot,
        )
        rows = [
            BoardScoreRecord(
                board_id=board_id, rank_position=int(r["rank_position"]),
                race_id=str(r["race_id"]), distance_tier=str(r["distance_tier"]),
                pace_score=float(r["pace_score"]), urgency_score=float(r["urgency_score"]),
                fatigue_score=float(r["fatigue_score"]), fused_score=float(r["fused_score"]),
                policy_edition=snapshot.edition_id, config_hash=snapshot.config_hash,
            )
            for r in result["board_rows"]
        ]
        board = self.pipe.leaderboard_service.finalize_board(board_id, rows)
        self.assertEqual(board.status, BoardStatus.QUARANTINED)

        verdict = self.pipe.request_race_board(board_id)
        self.assertEqual(verdict["verdict"], DeliveryVerdict.FALLBACK_LAST_GOOD)
        self.assertNotEqual(verdict["served_board"]["board_id"], board_id)

    def test_no_bulk_recompute_pending_when_no_fallback_exists(self) -> None:
        """Without a valid fallback the board stays PENDING_RECOMPUTE instead of a bulk recompute."""
        self.pipe.publish_policy_edition("ed-bad3", {"mmr_lambda": 0.2})
        bad = self._build("scope-nofallback")
        self.pipe.rollback_policy_edition("ed-2026-spring-v1")
        # A scope whose inputs were never cached cannot be auto-rebuilt.
        verdict = self.pipe.leaderboard_service.request_board(bad["board"]["board_id"])
        self.assertEqual(verdict["verdict"], DeliveryVerdict.PENDING_RECOMPUTE)
        self.assertIsNone(verdict["served_board"])

    def test_on_demand_recompute_replaces_quarantined_board_with_valid_edition(self) -> None:
        """A scope with cached inputs gets a single on-demand recompute and the old board is superseded."""
        self.pipe.publish_policy_edition("ed-bad4", {"mmr_lambda": 0.2})
        bad = self._build("scope-recompute")
        bad_id = bad["board"]["board_id"]
        fingerprint = bad["sample_fingerprint"]
        self.pipe.rollback_policy_edition("ed-2026-spring-v1")

        verdict = self.pipe.request_race_board(bad_id)
        self.assertEqual(verdict["verdict"], DeliveryVerdict.RECOMPUTED)
        served = verdict["served_board"]
        self.assertEqual(served["policy_edition"], "ed-2026-spring-v1")
        self.assertEqual(served["sample_fingerprint"], fingerprint)

        old = self.pipe.get_race_board(bad_id)
        self.assertEqual(old["status"], BoardStatus.SUPERSEDED)
        self.assertEqual(old["replaced_by_board_id"], served["board_id"])

    def test_same_sample_parity_before_and_after_rollback(self) -> None:
        """Recomputing the identical sample under the restored edition reproduces the original good board."""
        good = self._build("scope-parity")
        good_board = self.pipe.get_race_board(good["board"]["board_id"])
        expected_rows = [
            (r["rank_position"], r["race_id"], r["pace_score"], r["urgency_score"],
             r["fatigue_score"], r["fused_score"])
            for r in good_board["rows"]
        ]

        self.pipe.publish_policy_edition("ed-bad5", {"mmr_lambda": 0.2, "cutoff_half_life_hours": 4.0})
        self._build("scope-parity")
        self.pipe.rollback_policy_edition("ed-2026-spring-v1")

        rebuilt = self._build("scope-parity-recheck", edition="ed-2026-spring-v1")
        # Same sample fingerprint regardless of edition.
        self.assertEqual(rebuilt["sample_fingerprint"], good["sample_fingerprint"])
        rebuilt_rows = [
            (r["rank_position"], r["race_id"], r["pace_score"], r["urgency_score"],
             r["fatigue_score"], r["fused_score"])
            for r in rebuilt["board"]["rows"]
        ]
        self.assertEqual(rebuilt_rows, expected_rows)

    def test_rollback_event_records_board_adjudication(self) -> None:
        """The POLICY_ROLLBACK audit event captures which boards were quarantined."""
        self.pipe.publish_policy_edition("ed-bad6", {"mmr_lambda": 0.2})
        bad = self._build("scope-audit")
        self.pipe.rollback_policy_edition("ed-2026-spring-v1")
        events = self.pipe.log_service.list_version_events()
        rollback_event = next(e for e in events if e["event_type"] == "POLICY_ROLLBACK")
        adjudication = rollback_event["detail"]["board_adjudication"]
        self.assertIn(bad["board"]["board_id"], adjudication["quarantined_board_ids"])
        self.assertIn("ed-bad6", adjudication["invalidated_editions"])


class TestLeaderboardHTTPRoutes(unittest.TestCase):
    def test_board_build_list_get_and_request_over_http(self) -> None:
        """HTTP router exposes board build/list/get/request with edition stamps."""
        with tempfile.TemporaryDirectory() as tmp:
            router = create_app(db_path=Path(tmp) / "http.sqlite3")
            sample = _load_sample()
            st, out = router.dispatch("POST", "/api/v1/races/boards/build", sample)
            self.assertEqual(st, 200)
            board_id = out["board"]["board_id"]
            self.assertEqual(out["board"]["status"], BoardStatus.PUBLISHED)

            st, listed = router.dispatch("GET", "/api/v1/races/boards?include_rows=false")
            self.assertEqual(st, 200)
            self.assertEqual(len(listed["boards"]), 1)

            st, one = router.dispatch("GET", f"/api/v1/races/boards/{board_id}")
            self.assertEqual(st, 200)
            self.assertEqual(one["board_id"], board_id)
            self.assertTrue(all("config_hash" in row for row in one["rows"]))

            st, req = router.dispatch("POST", "/api/v1/races/boards/request", {"board_id": board_id})
            self.assertEqual(st, 200)
            self.assertEqual(req["verdict"], DeliveryVerdict.SERVE)

            st, missing = router.dispatch("GET", "/api/v1/races/boards/unknown-id")
            self.assertEqual(st, 404)
            self.assertEqual(missing["error"], "BOARD_NOT_FOUND")


if __name__ == "__main__":
    unittest.main()
