"""Independent contract, calibration, and OOD tests for pace_utility_scorer."""

from __future__ import annotations

import math
import unittest

from marathon_race_rank.pace_utility_scorer import (
    PaceUtilityService,
    RaceCandidate,
    RunnerProfile,
)
from marathon_race_rank.pace_utility_scorer.utility_model import (
    compute_pb_qualification_prob,
    project_riegel_finish_minutes,
    stabilized_softmax,
)


def _sample_runner() -> RunnerProfile:
    return RunnerProfile(
        runner_id="r-test-01",
        target_distance_km=42.195,
        weekly_mileage_km=65.0,
        pb_marathon_min=190.0,
        pb_half_min=89.0,
        elevation_tolerance_m=400.0,
        preferred_tiers=("Full 42k", "Half 21k"),
        calibration_temperature=1.25,
    )


def _make_race(
    race_id: str,
    sport_type: str = "road_running",
    distance_tier: str = "Full 42k",
    distance_km: float = 42.195,
    elevation_gain_m: float = 120.0,
    pb_qualifying_min: float = 195.0,
) -> RaceCandidate:
    return RaceCandidate(
        race_id=race_id,
        title=f"Race {race_id}",
        city="Shanghai",
        organizer_id="org_1",
        sport_type=sport_type,
        distance_tier=distance_tier,
        distance_km=distance_km,
        elevation_gain_m=elevation_gain_m,
        pb_qualifying_min=pb_qualifying_min,
        reg_open_utc="2026-03-01T00:00:00Z",
        reg_close_utc="2026-03-20T00:00:00Z",
    )


class TestPaceUtilityScorer(unittest.TestCase):
    def test_extreme_logits_softmax_oracle_parity(self) -> None:
        """Extreme +/-800 logits avoid exp overflow and match Decimal oracle."""
        extreme_logits = [-800.0, 798.5, 800.0, -780.0]
        with self.assertRaises(OverflowError):
            _ = [math.exp(x) for x in extreme_logits]

        probs, max_err = PaceUtilityService.softmax_with_oracle_parity(extreme_logits, temperature=1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertLess(max_err, 1e-6)

    def test_negative_extreme_logits_no_zero_division(self) -> None:
        """All-negative -800 logits do not underflow to 0/0 NaN."""
        probs, lse = stabilized_softmax([-800.0, -801.0, -799.5], temperature=1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertTrue(math.isfinite(lse))

    def test_ood_non_running_and_extreme_events_rejected(self) -> None:
        """Non-running or physically invalid events receive explicit OOD rejection."""
        runner = _sample_runner()
        svc = PaceUtilityService()
        cands = [
            _make_race("run-ok", sport_type="marathon", distance_km=42.195),
            _make_race("ood-swim", sport_type="swimming", distance_km=5.0),
            _make_race("ood-dist", sport_type="road_running", distance_km=600.0),
        ]
        results = svc.score_batch(runner, cands)
        by_id = {r.race_id: r for r in results}
        self.assertFalse(by_id["run-ok"].ood_rejected)
        self.assertGreater(by_id["run-ok"].calibrated_prob, 0.99)
        self.assertTrue(by_id["ood-swim"].ood_rejected)
        self.assertIn("OOD_NON_RUNNING_SPORT", by_id["ood-swim"].ood_reason)
        self.assertEqual(by_id["ood-swim"].calibrated_prob, 0.0)
        self.assertTrue(by_id["ood-dist"].ood_rejected)

    def test_temperature_calibration_reduces_ece(self) -> None:
        """Fitting calibration temperature reduces Expected Calibration Error."""
        svc = PaceUtilityService()
        # Overconfident uncalibrated logits where true winner is sometimes index 1.
        logits_groups = [
            [4.5, 1.0, -1.0],
            [4.2, 1.5, -1.2],
            [3.8, 2.0, -0.5],
            [3.5, 2.2, -0.8],
            [4.0, 1.2, -1.5],
        ]
        positives = [0, 1, 0, 1, 0]
        report = svc.calibrate_temperature(logits_groups, positives, ood_count=1)
        self.assertGreater(report.temperature, 1.0)
        self.assertLessEqual(report.ece_after, report.ece_before)
        self.assertEqual(report.ood_count, 1)

    def test_riegel_pb_projection_and_elevation_penalty(self) -> None:
        """Riegel scaling and elevation gain monotonically affect PB qualification probability."""
        runner = _sample_runner()
        proj_half = project_riegel_finish_minutes(runner, 21.0975)
        proj_full = project_riegel_finish_minutes(runner, 42.195)
        self.assertAlmostEqual(proj_half, 89.0, places=3)
        self.assertGreater(proj_full, 2.0 * proj_half)

        flat_race = _make_race("flat", elevation_gain_m=80.0, pb_qualifying_min=190.0)
        hilly_race = _make_race("hilly", elevation_gain_m=900.0, pb_qualifying_min=190.0)
        self.assertGreater(
            compute_pb_qualification_prob(runner, flat_race),
            compute_pb_qualification_prob(runner, hilly_race),
        )

    def test_empty_candidates_batch_safe(self) -> None:
        """Empty candidate batch returns an empty list cleanly."""
        svc = PaceUtilityService()
        self.assertEqual(svc.score_batch(_sample_runner(), []), [])
