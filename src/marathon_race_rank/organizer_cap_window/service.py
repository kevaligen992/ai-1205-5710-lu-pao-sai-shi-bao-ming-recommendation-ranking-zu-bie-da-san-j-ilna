"""Policy-version-aware organizer cap resolution and tier quota allocation service."""

from __future__ import annotations

from typing import Sequence

from marathon_race_rank.core import RaceSQLiteStore, compute_config_hash
from marathon_race_rank.organizer_cap_window.contracts import (
    AllocationRequest,
    PriorityRule,
    QuotaAllocationResult,
)
from marathon_race_rank.organizer_cap_window.quota_allocator import (
    hamilton_largest_remainder,
    resolve_rule_conflicts,
)
from marathon_race_rank.race_leaderboard.contracts import PolicySnapshot


class OrganizerCapService:
    """Computes conserved distance-tier quotas and resolves organizer cap priority conflicts."""

    MODULE_NAME = "organizer_cap_window"

    def __init__(self, store: RaceSQLiteStore | None = None) -> None:
        self.store = store
        self._active_stamp: tuple[str, str] = ("ed-default", "0")
        self._tier_weights: dict[str, float] = {
            "Full 42k": 0.35,
            "Half 21k": 0.35,
            "10k": 0.15,
            "Trail 50k": 0.15,
        }
        self._tier_caps: dict[str, int] = {
            "Full 42k": 6,
            "Half 21k": 6,
            "10k": 4,
            "Trail 50k": 4,
        }
        self._default_rules: list[PriorityRule] = []
        self._cache: dict[tuple[str, str, str], QuotaAllocationResult] = {}
        self.invalidation_count: int = 0
        self.sync_policy_from_store()

    def sync_policy_from_store(self) -> tuple[str, str]:
        """Synchronize tier weights/caps and rules when active policy edition changes."""
        if self.store is None:
            return self._active_stamp
        active = self.store.get_active_policy()
        if active is None:
            return self._active_stamp
        stamp = (str(active["edition_id"]), str(active["config_hash"]))
        if stamp != self._active_stamp:
            payload = active.get("payload", {})
            if "tier_weights" in payload and isinstance(payload["tier_weights"], dict):
                self._tier_weights = {str(k): float(v) for k, v in payload["tier_weights"].items()}
            if "tier_caps" in payload and isinstance(payload["tier_caps"], dict):
                self._tier_caps = {str(k): int(v) for k, v in payload["tier_caps"].items()}
            raw_rules = payload.get("organizer_rules", [])
            if isinstance(raw_rules, list):
                self._default_rules = [
                    PriorityRule(
                        rule_id=str(r["rule_id"]),
                        target_key=str(r["target_key"]),
                        priority=int(r["priority"]),
                        action=str(r.get("action", "CAP")),
                        cap_value=int(r["cap_value"]),
                        reason=str(r.get("reason", "")),
                    )
                    for r in raw_rules
                ]
            self.invalidate_cache(stamp[0], stamp[1])
        return self._active_stamp

    def invalidate_cache(
        self,
        edition_id: str,
        config_hash: str,
        tier_weights: dict[str, float] | None = None,
        tier_caps: dict[str, int] | None = None,
    ) -> None:
        """Clear cached quota plans and record updated policy stamp."""
        if tier_weights is not None:
            self._tier_weights = dict(tier_weights)
        if tier_caps is not None:
            self._tier_caps = dict(tier_caps)
        self._cache.clear()
        self._active_stamp = (edition_id, config_hash)
        self.invalidation_count += 1
        if self.store is not None:
            self.store.record_cache_epoch(self.MODULE_NAME, edition_id, config_hash)

    def resolve_organizer_caps(
        self,
        rules: Sequence[PriorityRule] | None = None,
    ) -> tuple[dict[str, int], list]:
        """Resolve organizer cap rules deterministically independent of input order."""
        self.sync_policy_from_store()
        active_rules = list(rules) if rules is not None else list(self._default_rules)
        winners, conflicts = resolve_rule_conflicts(active_rules)
        cap_map = {target: rule.cap_value for target, rule in winners.items()}
        return cap_map, conflicts

    def allocate_tier_quotas(
        self,
        request: AllocationRequest | None = None,
        total_slots: int = 10,
        rules: Sequence[PriorityRule] | None = None,
        pinned_snapshot: PolicySnapshot | None = None,
    ) -> QuotaAllocationResult:
        """Allocate conserved distance-tier quotas and resolve organizer priority conflicts.

        A supplied ``pinned_snapshot`` sources weights/caps from that exact edition and bypasses
        the shared mutable cache.
        """
        if pinned_snapshot is None:
            self.sync_policy_from_store()
            tier_weights = dict(self._tier_weights)
            tier_caps = dict(self._tier_caps)
            edition_id, config_hash = self._active_stamp
        else:
            payload = pinned_snapshot.payload
            tier_weights = {
                str(k): float(v)
                for k, v in payload.get("tier_weights", self._tier_weights).items()
            }
            tier_caps = {
                str(k): int(v)
                for k, v in payload.get("tier_caps", self._tier_caps).items()
            }
            edition_id, config_hash = pinned_snapshot.stamp()
        req = request or AllocationRequest(
            total_slots=total_slots,
            weights=tier_weights,
            caps=tier_caps,
        )
        active_rules = list(rules) if rules is not None else list(self._default_rules)
        sig = compute_config_hash(
            {
                "total_slots": req.total_slots,
                "weights": req.weights,
                "caps": req.caps,
                "floors": req.floors,
                "rules": sorted((r.priority, r.rule_id, r.target_key, r.cap_value) for r in active_rules),
            }
        )
        cache_key = (edition_id, config_hash, sig)
        if pinned_snapshot is None and cache_key in self._cache:
            return self._cache[cache_key]

        winners, conflicts = resolve_rule_conflicts(active_rules)
        effective_caps = dict(req.caps)
        for key, winner in winners.items():
            if key in req.weights:
                effective_caps[key] = min(effective_caps.get(key, req.total_slots), winner.cap_value)

        allocated, remainders = hamilton_largest_remainder(
            total_slots=req.total_slots,
            weights=req.weights,
            caps=effective_caps,
            floors=req.floors,
        )
        result = QuotaAllocationResult(
            allocated=allocated,
            total_requested=req.total_slots,
            total_allocated=sum(allocated.values()),
            remainders=remainders,
            rule_conflicts=conflicts,
            policy_version=f"{edition_id}:{config_hash}",
        )
        if pinned_snapshot is None:
            self._cache[cache_key] = result
        return result
