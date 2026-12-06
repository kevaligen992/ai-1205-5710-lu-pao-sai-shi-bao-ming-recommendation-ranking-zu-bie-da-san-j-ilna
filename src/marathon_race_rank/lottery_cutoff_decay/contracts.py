"""Data contracts for half-open registration windows and lottery cutoff urgency decay."""

from __future__ import annotations

from dataclasses import dataclass


class WindowStatus:
    """Registration window lifecycle states."""

    UPCOMING = "UPCOMING"
    OPEN = "OPEN"
    CLOSED_CUTOFF = "CLOSED_CUTOFF"
    INVALID_WINDOW = "INVALID_WINDOW"


@dataclass(frozen=True)
class CutoffPolicy:
    """Parameters governing exponential urgency near registration close."""

    half_life_hours: float = 48.0
    max_boost: float = 2.5
    surge_threshold_hours: float = 24.0
    surge_multiplier: float = 1.35


@dataclass(frozen=True)
class RegistrationWindowInput:
    """Minimal race registration window specification."""

    race_id: str
    reg_open_utc: str
    reg_close_utc: str


@dataclass(frozen=True)
class CutoffUrgencyResult:
    """Computed registration status, remaining hours, and cache-tagged urgency boost."""

    race_id: str
    window_status: str
    remaining_hours: float
    urgency_boost: float
    normalized_urgency: float
    policy_version: str
    cache_hit: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "race_id": self.race_id,
            "window_status": self.window_status,
            "remaining_hours": round(self.remaining_hours, 4),
            "urgency_boost": round(self.urgency_boost, 6),
            "normalized_urgency": round(self.normalized_urgency, 6),
            "policy_version": self.policy_version,
            "cache_hit": self.cache_hit,
        }
