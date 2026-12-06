"""Half-open registration interval checks and exponential lottery-cutoff urgency decay."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Sequence

from marathon_race_rank.lottery_cutoff_decay.contracts import CutoffPolicy, WindowStatus


def parse_utc_timestamp(ts_str: str) -> float:
    """Parse ISO-8601 timestamp (Z, +HH:MM, or naive UTC) into UTC epoch seconds."""
    text = ts_str.strip()
    if not text:
        raise ValueError("Empty timestamp string")
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp()


def classify_registration_window(now_epoch: float, open_epoch: float, close_epoch: float) -> tuple[str, float]:
    """Evaluate strict half-open registration window [reg_open, reg_close)."""
    if close_epoch <= open_epoch:
        return WindowStatus.INVALID_WINDOW, 0.0
    if now_epoch < open_epoch:
        hours_until_open = (open_epoch - now_epoch) / 3600.0
        return WindowStatus.UPCOMING, -hours_until_open
    if open_epoch <= now_epoch < close_epoch:
        remaining_hours = (close_epoch - now_epoch) / 3600.0
        return WindowStatus.OPEN, remaining_hours
    return WindowStatus.CLOSED_CUTOFF, 0.0


def compute_exponential_urgency(remaining_hours: float, policy: CutoffPolicy) -> float:
    """Compute exponential urgency boost that peaks as remaining_hours approaches zero."""
    if remaining_hours <= 0.0:
        return 0.0
    half_life = max(policy.half_life_hours, 1e-6)
    decay = math.exp(-math.log(2.0) * remaining_hours / half_life)
    boost = policy.max_boost * decay
    if remaining_hours <= policy.surge_threshold_hours:
        boost *= policy.surge_multiplier
    max_cap = policy.max_boost * max(1.0, policy.surge_multiplier)
    return min(max(boost, 0.0), max_cap)


def min_max_normalize_urgencies(values: Sequence[float]) -> list[float]:
    """Normalize urgency scores into [0, 1] safely even when all entries match."""
    if not values:
        return []
    low = min(values)
    high = max(values)
    span = high - low
    if span <= 1e-12:
        return [1.0 if v > 0.0 else 0.0 for v in values]
    return [(v - low) / span for v in values]
