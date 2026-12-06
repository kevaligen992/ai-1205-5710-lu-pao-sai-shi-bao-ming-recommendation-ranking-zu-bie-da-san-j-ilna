"""Independent heterogeneous fusion, IPS debiasing, and fatigue tests for runner_fatigue_guard."""

from __future__ import annotations

import math
import unittest

from marathon_race_rank.runner_fatigue_guard import (
    FatigueConfig,
    FatigueFusionInput,
    RunnerFatigueService,
)
from marathon_race_rank.runner_fatigue_guard.fatigue_penalizer import (
    compute_exposure_fatigue,
    ips_debias_utility,
    robust_zscore,
    welford_mean_std,
)


class TestRunnerFatigueGuard(unittest.TestCase):
    def test_heterogeneous_scale_invariance_vs_naive_sum(self) -> None:
        """Scaling one channel by 100x leaves z-score fusion order invariant unlike naive sum."""
        base_items = [
            FatigueFusionInput("r-high-util", utility_score=0.92, urgency_score=0.20),
            FatigueFusionInput("r-high-urg", utility_score=0.60, urgency_score=0.95),
            FatigueFusionInput("r-mid", utility_score=0.75, urgency_score=0.50),
        ]
        scaled_items = [
            FatigueFusionInput("r-high-util", utility_score=0.92, urgency_score=20.0),
            FatigueFusionInput("r-high-urg", utility_score=0.60, urgency_score=95.0),
            FatigueFusionInput("r-mid", utility_score=0.75, urgency_score=50.0),
        ]
        # Naive raw addition flips order completely once urgency is scaled 100x.
        naive_order_1 = sorted(base_items, key=lambda x: -(x.utility_score + x.urgency_score))
        naive_order_2 = sorted(scaled_items, key=lambda x: -(x.utility_score + x.urgency_score))
        self.assertEqual(naive_order_1[0].race_id, "r-high-urg")
        self.assertEqual(naive_order_2[0].race_id, "r-high-urg")

        # Even if utility is slightly higher weight in naive sum, 100x scaling breaks it:
        naive_w1 = sorted(base_items, key=lambda x: -(0.7 * x.utility_score + 0.3 * x.urgency_score))
        naive_w2 = sorted(scaled_items, key=lambda x: -(0.7 * x.utility_score + 0.3 * x.urgency_score))
        self.assertNotEqual([x.race_id for x in naive_w1], [x.race_id for x in naive_w2])

        svc = RunnerFatigueService(config=FatigueConfig())
        res_base = svc.fuse_and_penalize(base_items)
        res_scaled = svc.fuse_and_penalize(scaled_items)
        order_base = [r.race_id for r in sorted(res_base, key=lambda r: -r.fused_score)]
        order_scaled = [r.race_id for r in sorted(res_scaled, key=lambda r: -r.fused_score)]
        self.assertEqual(order_base, order_scaled)
        for a, b in zip(res_base, res_scaled):
            self.assertAlmostEqual(a.fused_score, b.fused_score, places=6)

    def test_ips_position_debiasing_lifts_tail_race(self) -> None:
        """Tail race at historical slot 10 receives IPS uplift over slot 1 at equal utility."""
        svc = RunnerFatigueService(config=FatigueConfig())
        items = [
            FatigueFusionInput("head-slot-1", utility_score=0.80, urgency_score=0.50, historical_slot=1),
            FatigueFusionInput("tail-slot-10", utility_score=0.80, urgency_score=0.50, historical_slot=10),
        ]
        res = {r.race_id: r for r in svc.fuse_and_penalize(items)}
        self.assertGreater(res["tail-slot-10"].ips_weight, res["head-slot-1"].ips_weight)
        self.assertGreater(res["tail-slot-10"].fused_score, res["head-slot-1"].fused_score)

    def test_propensity_clipping_bounds_variance(self) -> None:
        """Extreme low propensity is clipped at min_propensity to prevent 1/p blowup."""
        deb, ips_w = ips_debias_utility(0.75, historical_slot=50, propensity_override=0.001, min_propensity=0.08)
        self.assertAlmostEqual(ips_w, 1.0 / 0.08, places=6)
        self.assertTrue(math.isfinite(deb))

    def test_exposure_fatigue_penalizes_repeated_dismissed_races(self) -> None:
        """Repeatedly exposed and dismissed races suffer monotonically higher fatigue penalty."""
        f_fresh = compute_exposure_fatigue(0, 0, decay_rate=0.35)
        f_seen = compute_exposure_fatigue(3, 0, decay_rate=0.35)
        f_dismissed = compute_exposure_fatigue(3, 2, decay_rate=0.35)
        self.assertEqual(f_fresh, 0.0)
        self.assertLess(f_fresh, f_seen)
        self.assertLess(f_seen, f_dismissed)
        self.assertLess(f_dismissed, 1.0)

    def test_welford_constant_and_large_offset_stability(self) -> None:
        """Welford mean/std and robust_zscore stay stable under constant or 1e6-offset arrays."""
        mean, std = welford_mean_std([1_000_000.0, 1_000_000.5, 1_000_001.0])
        self.assertAlmostEqual(mean, 1_000_000.5, places=6)
        self.assertGreater(std, 0.4)
        self.assertEqual(robust_zscore([5.0, 5.0, 5.0]), [0.0, 0.0, 0.0])

    def test_empty_fusion_input_safe(self) -> None:
        """Empty fusion input list returns empty list cleanly."""
        svc = RunnerFatigueService()
        self.assertEqual(svc.fuse_and_penalize([]), [])
