"""Independent Hamilton quota conservation and rule-conflict tests for organizer_cap_window."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from marathon_race_rank.core import RaceSQLiteStore
from marathon_race_rank.organizer_cap_window import (
    AllocationRequest,
    OrganizerCapService,
    PriorityRule,
)
from marathon_race_rank.organizer_cap_window.quota_allocator import (
    hamilton_largest_remainder,
    resolve_rule_conflicts,
)


class TestOrganizerCapWindow(unittest.TestCase):
    def test_hamilton_largest_remainder_conserves_exact_sum(self) -> None:
        """Naive round() loses slots; Hamilton remainder conserves exact total."""
        weights = {"Full 42k": 0.333, "Half 21k": 0.333, "10k": 0.167, "Trail 50k": 0.167}
        naive_11 = sum(round(11 * w) for w in weights.values())
        self.assertNotEqual(naive_11, 11)  # 4 + 4 + 2 + 2 = 12 != 11

        allocated, _ = hamilton_largest_remainder(total_slots=11, weights=weights)
        self.assertEqual(sum(allocated.values()), 11)
        self.assertEqual(allocated["Full 42k"], 4)
        self.assertEqual(allocated["Half 21k"], 3)
        self.assertEqual(allocated["10k"], 2)
        self.assertEqual(allocated["Trail 50k"], 2)

    def test_hamilton_respects_caps_and_redistributes_surplus(self) -> None:
        """Capped tiers spill surplus slots to uncapped tiers while conserving total."""
        weights = {"Full 42k": 0.70, "Half 21k": 0.20, "10k": 0.10}
        caps = {"Full 42k": 4, "Half 21k": 6, "10k": 6}
        allocated, _ = hamilton_largest_remainder(total_slots=10, weights=weights, caps=caps)
        self.assertEqual(allocated["Full 42k"], 4)
        self.assertEqual(sum(allocated.values()), 10)
        self.assertGreater(allocated["Half 21k"], 2)

    def test_rule_conflict_resolution_order_independent(self) -> None:
        """Permuting rule input order produces identical priority winner and conflicts."""
        r_med = PriorityRule("R-MED-01", "org_metro", 10, "CAP", 2, "Medical station limit")
        r_city = PriorityRule("R-CITY-02", "org_metro", 20, "CAP", 3, "Municipal road permit")
        r_sponsor = PriorityRule("R-SPONSOR-03", "org_metro", 50, "CAP", 6, "Sponsor target")

        w1, c1 = resolve_rule_conflicts([r_sponsor, r_city, r_med])
        w2, c2 = resolve_rule_conflicts([r_med, r_sponsor, r_city])
        self.assertEqual(w1["org_metro"].rule_id, "R-MED-01")
        self.assertEqual(w1["org_metro"].cap_value, 2)
        self.assertEqual(w1["org_metro"], w2["org_metro"])
        self.assertEqual(c1, c2)
        self.assertEqual(c1[0].overridden_rule_ids, ("R-CITY-02", "R-SPONSOR-03"))

    def test_tie_break_determinism_on_equal_priority(self) -> None:
        """Equal numeric priority breaks deterministically by lexicographic rule_id."""
        r_b = PriorityRule("R-BETA", "org_lake", 15, "CAP", 4, "Rule B")
        r_a = PriorityRule("R-ALPHA", "org_lake", 15, "CAP", 2, "Rule A")
        winners_ab, _ = resolve_rule_conflicts([r_b, r_a])
        winners_ba, _ = resolve_rule_conflicts([r_a, r_b])
        self.assertEqual(winners_ab["org_lake"].rule_id, "R-ALPHA")
        self.assertEqual(winners_ab["org_lake"], winners_ba["org_lake"])

    def test_service_policy_sync_updates_quotas(self) -> None:
        """OrganizerCapService syncs new tier weights when SQLite policy edition changes."""
        with tempfile.TemporaryDirectory() as tmp:
            store = RaceSQLiteStore(
                db_path=Path(tmp) / "caps.sqlite3",
                initial_policy={
                    "edition_id": "ed-c1",
                    "tier_weights": {"Full 42k": 0.25, "Half 21k": 0.25, "10k": 0.25, "Trail 50k": 0.25},
                    "tier_caps": {"Full 42k": 6, "Half 21k": 6, "10k": 6, "Trail 50k": 6},
                },
            )
            svc = OrganizerCapService(store=store)
            res1 = svc.allocate_tier_quotas(total_slots=8)
            self.assertEqual(res1.allocated["Full 42k"], 2)

            store.save_policy_edition(
                "ed-c2",
                {
                    "tier_weights": {"Full 42k": 0.625, "Half 21k": 0.125, "10k": 0.125, "Trail 50k": 0.125},
                    "tier_caps": {"Full 42k": 6, "Half 21k": 6, "10k": 6, "Trail 50k": 6},
                },
                activate=True,
            )
            res2 = svc.allocate_tier_quotas(total_slots=8)
            self.assertEqual(res2.allocated["Full 42k"], 5)
            self.assertEqual(res2.total_allocated, 8)

    def test_zero_slots_and_caps_below_request(self) -> None:
        """Zero slots or tight caps allocate safely without raising errors."""
        svc = OrganizerCapService()
        zero_res = svc.allocate_tier_quotas(
            request=AllocationRequest(total_slots=0, weights={"Full 42k": 0.5, "10k": 0.5})
        )
        self.assertEqual(zero_res.total_allocated, 0)

        tight_res = svc.allocate_tier_quotas(
            request=AllocationRequest(
                total_slots=10,
                weights={"Full 42k": 0.6, "10k": 0.4},
                caps={"Full 42k": 2, "10k": 3},
            )
        )
        self.assertEqual(tight_res.total_allocated, 5)
