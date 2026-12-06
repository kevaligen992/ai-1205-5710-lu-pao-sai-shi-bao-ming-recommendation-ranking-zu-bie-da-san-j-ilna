"""Hamilton largest-remainder quota allocation and deterministic rule conflict resolution."""

from __future__ import annotations

import math
from typing import Sequence

from marathon_race_rank.organizer_cap_window.contracts import (
    PriorityRule,
    RuleConflictRecord,
)


def resolve_rule_conflicts(
    rules: Sequence[PriorityRule],
) -> tuple[dict[str, PriorityRule], list[RuleConflictRecord]]:
    """Resolve multi-rule hits deterministically by (priority, rule_id) order."""
    grouped: dict[str, list[PriorityRule]] = {}
    for rule in rules:
        grouped.setdefault(rule.target_key, []).append(rule)

    winners: dict[str, PriorityRule] = {}
    conflicts: list[RuleConflictRecord] = []

    for target_key in sorted(grouped):
        ordered = sorted(grouped[target_key], key=lambda r: (int(r.priority), r.rule_id))
        winner = ordered[0]
        winners[target_key] = winner
        if len(ordered) > 1:
            overridden = tuple(r.rule_id for r in ordered[1:])
            conflicts.append(
                RuleConflictRecord(
                    target_key=target_key,
                    winning_rule_id=winner.rule_id,
                    overridden_rule_ids=overridden,
                    final_cap=winner.cap_value,
                    resolution_reason=(
                        f"priority {winner.priority} ({winner.rule_id}) superseded {','.join(overridden)}"
                    ),
                )
            )
    return winners, conflicts


def hamilton_largest_remainder(
    total_slots: int,
    weights: dict[str, float],
    caps: dict[str, int] | None = None,
    floors: dict[str, int] | None = None,
) -> tuple[dict[str, int], dict[str, float]]:
    """Allocate integer slots conserving exact total via Hamilton largest-remainder."""
    if total_slots < 0:
        raise ValueError(f"total_slots must be non-negative, got {total_slots}")
    if not weights or total_slots == 0:
        return {k: 0 for k in weights}, {k: 0.0 for k in weights}

    keys = sorted(weights.keys())
    cap_map = {k: max(0, int((caps or {}).get(k, total_slots))) for k in keys}
    floor_map = {k: min(cap_map[k], max(0, int((floors or {}).get(k, 0)))) for k in keys}

    max_possible = sum(cap_map.values())
    target_total = min(total_slots, max_possible)

    sanitized = {k: max(0.0, float(weights[k])) for k in keys}
    weight_sum = sum(sanitized.values())
    if weight_sum <= 0.0:
        sanitized = {k: 1.0 for k in keys}
        weight_sum = float(len(keys))

    allocated = {k: 0 for k in keys}
    remainders = {k: 0.0 for k in keys}

    # First satisfy floor constraints within target_total.
    floor_sum = sum(floor_map.values())
    if floor_sum <= target_total:
        for k in keys:
            allocated[k] = floor_map[k]
        remaining_slots = target_total - floor_sum
    else:
        # Proportional downscale if floors alone exceed target_total.
        remaining_slots = target_total

    # Iterative Hamilton distribution respecting per-key caps.
    active_keys = [k for k in keys if allocated[k] < cap_map[k]]
    while remaining_slots > 0 and active_keys:
        active_weight_sum = sum(sanitized[k] for k in active_keys)
        if active_weight_sum <= 0.0:
            active_weight_sum = float(len(active_keys))
            shares = {k: remaining_slots / active_weight_sum for k in active_keys}
        else:
            shares = {k: remaining_slots * (sanitized[k] / active_weight_sum) for k in active_keys}

        step_added = 0
        next_remainders: dict[str, float] = {}
        for k in active_keys:
            headroom = cap_map[k] - allocated[k]
            floor_add = min(headroom, math.floor(shares[k]))
            allocated[k] += floor_add
            step_added += floor_add
            next_remainders[k] = shares[k] - floor_add if allocated[k] < cap_map[k] else -1.0
            remainders[k] = shares[k] - math.floor(shares[k])

        remaining_slots -= step_added
        if remaining_slots == 0:
            break

        candidates = [k for k in active_keys if allocated[k] < cap_map[k]]
        if not candidates:
            break
        candidates.sort(key=lambda k: (-next_remainders[k], -sanitized[k], k))
        distributed = False
        for k in candidates:
            if remaining_slots == 0:
                break
            if allocated[k] < cap_map[k]:
                allocated[k] += 1
                remaining_slots -= 1
                distributed = True
        if not distributed:
            break
        active_keys = [k for k in keys if allocated[k] < cap_map[k]]

    if sum(allocated.values()) != target_total:
        raise AssertionError(
            f"Slot conservation violated: expected {target_total}, got {sum(allocated.values())}"
        )
    return allocated, remainders
