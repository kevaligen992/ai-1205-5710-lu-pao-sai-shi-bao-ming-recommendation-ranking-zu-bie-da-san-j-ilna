"""Data contracts for heterogeneous score calibration, IPS debiasing, and fatigue guard."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FatigueConfig:
    """Configuration for Welford z-score fusion, IPS propensity clipping, and fatigue decay."""

    decay_rate: float = 0.35
    min_propensity: float = 0.08
    position_power: float = 0.65
    zscore_eps: float = 1e-9
    w_utility: float = 0.55
    w_urgency: float = 0.30
    w_fatigue: float = -0.15


@dataclass(frozen=True)
class FatigueFusionInput:
    """Per-race heterogeneous signals entering debiasing and fatigue penalty fusion."""

    race_id: str
    utility_score: float
    urgency_score: float
    historical_slot: int = 1
    propensity_override: float | None = None
    prior_exposures: int = 0
    dismissed_count: int = 0


@dataclass(frozen=True)
class DebiasedScoreResult:
    """Scale-invariant z-score calibrated and IPS-debiased fused race score."""

    race_id: str
    z_utility: float
    z_urgency: float
    z_fatigue: float
    ips_weight: float
    fatigue_penalty: float
    fused_score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "race_id": self.race_id,
            "z_utility": round(self.z_utility, 6),
            "z_urgency": round(self.z_urgency, 6),
            "z_fatigue": round(self.z_fatigue, 6),
            "ips_weight": round(self.ips_weight, 6),
            "fatigue_penalty": round(self.fatigue_penalty, 6),
            "fused_score": round(self.fused_score, 6),
        }
