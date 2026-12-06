"""Welford z-score calibration, IPS position debiasing, and exponential exposure fatigue."""

from __future__ import annotations

import math
from typing import Sequence


def welford_mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Compute numerically stable population mean and std via Welford's single-pass algorithm."""
    if not values:
        return 0.0, 0.0
    count = 0
    mean = 0.0
    m2 = 0.0
    for val in values:
        x = float(val)
        count += 1
        delta = x - mean
        mean += delta / count
        delta2 = x - mean
        m2 += delta * delta2
    variance = max(0.0, m2 / count)
    return mean, math.sqrt(variance)


def robust_zscore(values: Sequence[float], eps: float = 1e-9) -> list[float]:
    """Normalize heterogeneous channel scores so constant scaling leaves rank order invariant."""
    if not values:
        return []
    mean, std = welford_mean_std(values)
    if std <= eps:
        return [0.0 for _ in values]
    return [(float(v) - mean) / std for v in values]


def position_propensity(
    position_1idx: int,
    power: float = 0.65,
    min_propensity: float = 0.08,
) -> float:
    """Estimate click/examination propensity at 1-indexed display slot with lower-bound clipping."""
    pos = max(1, int(position_1idx))
    raw_prop = 1.0 / (pos ** max(0.0, float(power)))
    return max(min_propensity, min(1.0, raw_prop))


def ips_debias_utility(
    raw_utility: float,
    historical_slot: int,
    propensity_override: float | None = None,
    position_power: float = 0.65,
    min_propensity: float = 0.08,
) -> tuple[float, float]:
    """Apply clipped Inverse Propensity Scoring (IPS) to lift tail-slot high-utility races."""
    if propensity_override is not None and propensity_override > 0.0:
        prop = max(min_propensity, min(1.0, float(propensity_override)))
    else:
        prop = position_propensity(historical_slot, power=position_power, min_propensity=min_propensity)
    ips_weight = 1.0 / prop
    # Smooth logarithmic dampening prevents extreme variance explosion on rare deep slots.
    debiased = float(raw_utility) * (1.0 + 0.35 * math.log1p(ips_weight - 1.0))
    return debiased, ips_weight


def compute_exposure_fatigue(
    prior_exposures: int,
    dismissed_count: int,
    decay_rate: float = 0.35,
) -> float:
    """Compute bounded [0, 1) exposure fatigue penalty for recently seen or skipped races."""
    effective_hits = max(0, int(prior_exposures)) + 1.5 * max(0, int(dismissed_count))
    if effective_hits <= 0.0:
        return 0.0
    return 1.0 - math.exp(-max(0.0, float(decay_rate)) * effective_hits)
