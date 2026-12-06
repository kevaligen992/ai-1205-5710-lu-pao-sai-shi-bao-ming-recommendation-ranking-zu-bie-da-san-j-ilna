"""Data contracts for runner-race pace compatibility, calibration, and OOD checks."""

from __future__ import annotations

from dataclasses import dataclass, field


VALID_RUNNING_SPORTS = frozenset({
    "road_running",
    "marathon",
    "half_marathon",
    "10k_road",
    "trail_running",
})


@dataclass(frozen=True)
class RunnerProfile:
    """Target runner physiological and preference profile."""

    runner_id: str
    target_distance_km: float
    weekly_mileage_km: float
    pb_marathon_min: float
    pb_half_min: float
    elevation_tolerance_m: float
    preferred_tiers: tuple[str, ...] = ("Full 42k", "Half 21k")
    calibration_temperature: float = 1.25


@dataclass(frozen=True)
class RaceCandidate:
    """Candidate road-running or event record entering fine-grained scoring."""

    race_id: str
    title: str
    city: str
    organizer_id: str
    sport_type: str
    distance_tier: str
    distance_km: float
    elevation_gain_m: float
    pb_qualifying_min: float
    reg_open_utc: str
    reg_close_utc: str
    historical_slot: int = 1
    historical_propensity: float = 1.0
    prior_exposures: int = 0
    dismissed_count: int = 0
    tags: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PaceScoreResult:
    """Per-candidate pace utility, calibration, and OOD verdict."""

    race_id: str
    raw_logit: float
    calibrated_prob: float
    pb_qual_prob: float
    elevation_fit: float
    ood_rejected: bool
    ood_reason: str
    energy_score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "race_id": self.race_id,
            "raw_logit": round(self.raw_logit, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "pb_qual_prob": round(self.pb_qual_prob, 6),
            "elevation_fit": round(self.elevation_fit, 6),
            "ood_rejected": self.ood_rejected,
            "ood_reason": self.ood_reason,
            "energy_score": round(self.energy_score, 6),
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Temperature-scaling calibration summary and OOD rejection counters."""

    ece_before: float
    ece_after: float
    temperature: float
    sample_count: int
    ood_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
            "temperature": round(self.temperature, 6),
            "sample_count": self.sample_count,
            "ood_count": self.ood_count,
        }
