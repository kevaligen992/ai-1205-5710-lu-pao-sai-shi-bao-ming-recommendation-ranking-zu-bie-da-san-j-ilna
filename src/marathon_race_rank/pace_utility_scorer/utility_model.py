"""Numerically stable softmax, Riegel PB projection, temperature scaling, and OOD gating."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Sequence

from marathon_race_rank.pace_utility_scorer.contracts import (
    RaceCandidate,
    RunnerProfile,
    VALID_RUNNING_SPORTS,
)


def stable_sigmoid(value: float) -> float:
    """Compute 1 / (1 + exp(-x)) without overflow on extreme magnitudes."""
    if value >= 0.0:
        z = math.exp(-min(value, 500.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -500.0))
    return z / (1.0 + z)


def stabilized_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[list[float], float]:
    """Compute temperature-scaled softmax and LogSumExp via max-shift stabilization."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if not logits:
        return [], 0.0
    scaled = [float(x) / float(temperature) for x in logits]
    max_val = max(scaled)
    if not math.isfinite(max_val):
        raise ValueError("logits contain non-finite values")
    exps = [math.exp(x - max_val) for x in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(scaled)
        return [uniform for _ in scaled], max_val
    probs = [val / denom for val in exps]
    logsumexp = max_val + math.log(denom)
    return probs, logsumexp


def decimal_softmax_oracle(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """High-precision Decimal reference oracle for stabilized softmax verification."""
    if not logits:
        return []
    getcontext().prec = 60
    temp = Decimal(str(temperature))
    scaled = [Decimal(str(x)) / temp for x in logits]
    max_v = max(scaled)
    exps = [(x - max_v).exp() for x in scaled]
    total = sum(exps)
    return [float(e / total) for e in exps]


def compute_free_energy(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy -T * LogSumExp(logits / T) for OOD gating."""
    if not logits:
        return 0.0
    _, lse = stabilized_softmax(logits, temperature=temperature)
    return -float(temperature) * lse


def project_riegel_finish_minutes(runner: RunnerProfile, distance_km: float) -> float:
    """Project finish time using Riegel power-law endurance scaling T2 = T1 * (D2/D1)^1.06."""
    if distance_km <= 0.0:
        return 0.0
    if runner.pb_half_min > 0.0 and distance_km <= 25.0:
        base_time = runner.pb_half_min
        base_dist = 21.0975
    else:
        base_time = max(runner.pb_marathon_min, 120.0)
        base_dist = 42.195
    return base_time * ((distance_km / base_dist) ** 1.06)


def detect_ood_candidate(
    candidate: RaceCandidate,
    runner: RunnerProfile,
    energy_threshold: float = -1.2,
) -> tuple[bool, str, float]:
    """Reject non-running or physically malformed OOD candidates."""
    sport_norm = candidate.sport_type.strip().lower()
    if sport_norm not in VALID_RUNNING_SPORTS:
        return True, f"OOD_NON_RUNNING_SPORT:{sport_norm}", 10.0
    if not (0.5 <= candidate.distance_km <= 250.0) or not math.isfinite(candidate.distance_km):
        return True, "OOD_DISTANCE_OUT_OF_RANGE", 10.0
    if candidate.elevation_gain_m < 0.0 or candidate.elevation_gain_m > 12000.0:
        return True, "OOD_ELEVATION_OUT_OF_RANGE", 10.0
    if candidate.pb_qualifying_min < 0.0:
        return True, "OOD_NEGATIVE_QUALIFYING_TIME", 10.0

    dist_z = abs(candidate.distance_km - runner.target_distance_km) / max(runner.target_distance_km, 10.0)
    elev_z = max(0.0, candidate.elevation_gain_m - runner.elevation_tolerance_m) / max(
        runner.elevation_tolerance_m, 400.0
    )
    pseudo_logits = [max(-5.0, 2.5 - 1.6 * dist_z - 0.55 * elev_z), -2.5]
    energy = compute_free_energy(pseudo_logits, temperature=runner.calibration_temperature)
    if dist_z > 3.5 or elev_z > 10.0 or energy > -energy_threshold:
        return True, "OOD_HIGH_FEATURE_ENERGY", energy
    return False, "IN_DISTRIBUTION", energy


def compute_pb_qualification_prob(runner: RunnerProfile, candidate: RaceCandidate) -> float:
    """Estimate probability that runner beats race PB/BQ qualifying cutoff."""
    projected = project_riegel_finish_minutes(runner, candidate.distance_km)
    elevation_penalty = 0.012 * max(0.0, candidate.elevation_gain_m - 150.0)
    effective_finish = projected + elevation_penalty
    if candidate.pb_qualifying_min <= 0.0:
        return 0.85
    margin = candidate.pb_qualifying_min - effective_finish
    return stable_sigmoid(margin / 12.0)


def score_candidate_logit(runner: RunnerProfile, candidate: RaceCandidate) -> tuple[float, float, float]:
    """Compute compatibility raw logit, PB qualification probability, and elevation fit."""
    dist_ratio = abs(candidate.distance_km - runner.target_distance_km) / max(runner.target_distance_km, 5.0)
    distance_fit = max(-4.0, 2.6 - 3.2 * dist_ratio)

    elev_excess = max(0.0, candidate.elevation_gain_m - runner.elevation_tolerance_m)
    elevation_fit = math.exp(-elev_excess / max(runner.elevation_tolerance_m * 0.8, 150.0))

    readiness_ratio = runner.weekly_mileage_km / max(candidate.distance_km * 1.15, 10.0)
    readiness_term = 1.4 * math.tanh(readiness_ratio - 0.8)

    pb_qual_prob = compute_pb_qualification_prob(runner, candidate)
    tier_bonus = 0.65 if candidate.distance_tier in runner.preferred_tiers else -0.25

    raw_logit = distance_fit + 1.8 * (elevation_fit - 0.5) + readiness_term + 1.6 * (pb_qual_prob - 0.5) + tier_bonus
    return raw_logit, pb_qual_prob, elevation_fit


def compute_ece(probs: Sequence[float], labels: Sequence[int], num_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    if not probs or len(probs) != len(labels):
        return 0.0
    total = len(probs)
    ece = 0.0
    for bin_idx in range(num_bins):
        low = bin_idx / num_bins
        high = (bin_idx + 1) / num_bins
        indices = [
            idx
            for idx, p in enumerate(probs)
            if (low <= p < high) or (bin_idx == num_bins - 1 and p == 1.0)
        ]
        if not indices:
            continue
        avg_conf = sum(probs[i] for i in indices) / len(indices)
        avg_acc = sum(labels[i] for i in indices) / len(indices)
        ece += (len(indices) / total) * abs(avg_acc - avg_conf)
    return ece


def fit_temperature(
    logits_groups: Sequence[Sequence[float]],
    positive_indices: Sequence[int],
    grid: Sequence[float] | None = None,
) -> tuple[float, float, float]:
    """Grid-search temperature T minimizing binary/listwise calibration error (ECE)."""
    if not logits_groups or len(logits_groups) != len(positive_indices):
        return 1.0, 0.0, 0.0
    candidates = list(grid) if grid is not None else [round(0.5 + 0.1 * i, 2) for i in range(36)]

    def _eval_temp(temp: float) -> float:
        flat_probs: list[float] = []
        flat_labels: list[int] = []
        for logits, pos_idx in zip(logits_groups, positive_indices):
            probs, _ = stabilized_softmax(logits, temperature=temp)
            for idx, prob in enumerate(probs):
                flat_probs.append(prob)
                flat_labels.append(1 if idx == pos_idx else 0)
        return compute_ece(flat_probs, flat_labels)

    ece_before = _eval_temp(1.0)
    best_temp = 1.0
    best_ece = ece_before
    for temp in candidates:
        ece_val = _eval_temp(temp)
        if ece_val < best_ece - 1e-9:
            best_ece = ece_val
            best_temp = temp
    return best_temp, ece_before, best_ece
