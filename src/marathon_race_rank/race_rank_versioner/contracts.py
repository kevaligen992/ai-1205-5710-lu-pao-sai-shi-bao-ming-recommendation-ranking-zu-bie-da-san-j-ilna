"""Data contracts for policy edition management, DAG validation, and cache invalidation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class StageDependency:
    """Directed dependency edge in the ranking pipeline stage graph."""

    stage_name: str
    depends_on: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PolicyEdition:
    """Immutable ranking policy snapshot persisted to SQLite WAL."""

    edition_id: str
    config_hash: str
    tier_weights: dict[str, float]
    tier_caps: dict[str, int]
    cutoff_half_life_hours: float
    cutoff_max_boost: float
    mmr_lambda: float
    sliding_window_size: int
    max_per_tier_in_window: int


@dataclass(frozen=True)
class VersionPublishResult:
    """Cross-module propagation receipt after publishing or rolling back a policy edition."""

    edition_id: str
    config_hash: str
    previous_edition_id: str | None
    invalidated_modules: tuple[str, ...]
    dag_order: tuple[str, ...]
    audit_event_id: str
    conflict_rebased: bool = False
    base_edition_id: str | None = None
    concurrent_edition_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "edition_id": self.edition_id,
            "config_hash": self.config_hash,
            "previous_edition_id": self.previous_edition_id,
            "invalidated_modules": list(self.invalidated_modules),
            "dag_order": list(self.dag_order),
            "audit_event_id": self.audit_event_id,
            "conflict_rebased": self.conflict_rebased,
            "base_edition_id": self.base_edition_id,
            "concurrent_edition_id": self.concurrent_edition_id,
        }
