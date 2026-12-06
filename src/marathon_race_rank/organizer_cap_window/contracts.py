"""Data contracts for Hamilton slot quota allocation and deterministic rule resolution."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PriorityRule:
    """Rule governing organizer or distance-tier slot limits with explicit numeric priority."""

    rule_id: str
    target_key: str
    priority: int
    action: str
    cap_value: int
    reason: str


@dataclass(frozen=True)
class RuleConflictRecord:
    """Audit record documenting which rule won when multiple rules hit the same target."""

    target_key: str
    winning_rule_id: str
    overridden_rule_ids: tuple[str, ...]
    final_cap: int
    resolution_reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "target_key": self.target_key,
            "winning_rule_id": self.winning_rule_id,
            "overridden_rule_ids": list(self.overridden_rule_ids),
            "final_cap": self.final_cap,
            "resolution_reason": self.resolution_reason,
        }


@dataclass(frozen=True)
class AllocationRequest:
    """Input specification for Hamilton quota distribution across tiers or organizers."""

    total_slots: int
    weights: dict[str, float]
    caps: dict[str, int] = field(default_factory=dict)
    floors: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class QuotaAllocationResult:
    """Exact-sum conserved slot allocation and resolved conflict records."""

    allocated: dict[str, int]
    total_requested: int
    total_allocated: int
    remainders: dict[str, float]
    rule_conflicts: list[RuleConflictRecord]
    policy_version: str

    def to_dict(self) -> dict[str, object]:
        return {
            "allocated": dict(self.allocated),
            "total_requested": self.total_requested,
            "total_allocated": self.total_allocated,
            "remainders": {k: round(v, 6) for k, v in self.remainders.items()},
            "rule_conflicts": [c.to_dict() for c in self.rule_conflicts],
            "policy_version": self.policy_version,
        }
