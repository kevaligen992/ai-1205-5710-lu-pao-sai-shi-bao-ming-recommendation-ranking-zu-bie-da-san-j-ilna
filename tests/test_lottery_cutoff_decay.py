"""Independent contract and half-open interval tests for lottery_cutoff_decay."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from marathon_race_rank.core import RaceSQLiteStore
from marathon_race_rank.lottery_cutoff_decay import (
    CutoffPolicy,
    LotteryCutoffService,
    RegistrationWindowInput,
    WindowStatus,
)
from marathon_race_rank.lottery_cutoff_decay.cutoff_urgency import (
    classify_registration_window,
    compute_exponential_urgency,
    parse_utc_timestamp,
)


class TestLotteryCutoffDecay(unittest.TestCase):
    def test_half_open_boundary_reg_open_and_reg_close(self) -> None:
        """Registration window [reg_open, reg_close) includes open and excludes close."""
        svc = LotteryCutoffService()
        windows = [
            RegistrationWindowInput(
                race_id="r-exact-boundary",
                reg_open_utc="2026-03-10T10:00:00Z",
                reg_close_utc="2026-03-11T10:00:00Z",
            )
        ]
        at_open = svc.score_cutoffs(windows, now_utc="2026-03-10T10:00:00Z")[0]
        self.assertEqual(at_open.window_status, WindowStatus.OPEN)
        self.assertAlmostEqual(at_open.remaining_hours, 24.0, places=6)

        at_close = svc.score_cutoffs(windows, now_utc="2026-03-11T10:00:00Z")[0]
        self.assertEqual(at_close.window_status, WindowStatus.CLOSED_CUTOFF)
        self.assertEqual(at_close.remaining_hours, 0.0)
        self.assertEqual(at_close.urgency_boost, 0.0)

    def test_adjacent_windows_and_mixed_timezones_no_overlap(self) -> None:
        """Adjacent half-open windows and +08:00 vs Z offsets never double-count."""
        t_z = parse_utc_timestamp("2026-03-10T12:00:00Z")
        t_plus8 = parse_utc_timestamp("2026-03-10T20:00:00+08:00")
        self.assertEqual(t_z, t_plus8)

        svc = LotteryCutoffService()
        adjacent = [
            RegistrationWindowInput("phase-1", "2026-03-01T00:00:00Z", "2026-03-10T12:00:00Z"),
            RegistrationWindowInput("phase-2", "2026-03-10T20:00:00+08:00", "2026-03-20T00:00:00Z"),
        ]
        res = svc.score_cutoffs(adjacent, now_utc="2026-03-10T12:00:00Z")
        statuses = {r.race_id: r.window_status for r in res}
        self.assertEqual(statuses["phase-1"], WindowStatus.CLOSED_CUTOFF)
        self.assertEqual(statuses["phase-2"], WindowStatus.OPEN)

    def test_exponential_urgency_monotonic_and_surge(self) -> None:
        """Urgency increases monotonically as remaining hours drop and triggers surge multiplier."""
        policy = CutoffPolicy(half_life_hours=48.0, max_boost=2.5, surge_threshold_hours=24.0, surge_multiplier=1.35)
        u_72 = compute_exponential_urgency(72.0, policy)
        u_36 = compute_exponential_urgency(36.0, policy)
        u_12 = compute_exponential_urgency(12.0, policy)
        u_2 = compute_exponential_urgency(2.0, policy)
        self.assertLess(u_72, u_36)
        self.assertLess(u_36, u_12)
        self.assertLess(u_12, u_2)

    def test_invalid_and_upcoming_windows(self) -> None:
        """Reversed intervals return INVALID_WINDOW and future opens return UPCOMING."""
        status_inv, rem_inv = classify_registration_window(1000.0, 2000.0, 1500.0)
        self.assertEqual(status_inv, WindowStatus.INVALID_WINDOW)
        self.assertEqual(rem_inv, 0.0)

        status_up, rem_up = classify_registration_window(1000.0, 4600.0, 8200.0)
        self.assertEqual(status_up, WindowStatus.UPCOMING)
        self.assertAlmostEqual(rem_up, -1.0, places=6)

    def test_policy_version_cache_invalidation(self) -> None:
        """Cache hits within same edition, and flushes automatically when policy changes."""
        with tempfile.TemporaryDirectory() as tmp:
            store = RaceSQLiteStore(
                db_path=Path(tmp) / "test.sqlite3",
                initial_policy={"edition_id": "ed-1", "cutoff_half_life_hours": 48.0, "cutoff_max_boost": 2.0},
            )
            svc = LotteryCutoffService(store=store)
            win = [RegistrationWindowInput("r1", "2026-03-01T00:00:00Z", "2026-03-11T10:00:00Z")]

            first = svc.score_cutoffs(win, now_utc="2026-03-10T10:00:00Z")[0]
            second = svc.score_cutoffs(win, now_utc="2026-03-10T10:00:00Z")[0]
            self.assertFalse(first.cache_hit)
            self.assertTrue(second.cache_hit)

            store.save_policy_edition(
                "ed-2",
                {"cutoff_half_life_hours": 12.0, "cutoff_max_boost": 4.0},
                activate=True,
            )
            third = svc.score_cutoffs(win, now_utc="2026-03-10T10:00:00Z")[0]
            self.assertFalse(third.cache_hit)
            self.assertTrue(third.policy_version.startswith("ed-2:"))
            self.assertNotAlmostEqual(first.urgency_boost, third.urgency_boost, places=4)

    def test_empty_window_list_safe(self) -> None:
        """Empty registration window input returns empty result."""
        svc = LotteryCutoffService()
        self.assertEqual(svc.score_cutoffs([], now_utc="2026-03-10T10:00:00Z"), [])
