"""Data contracts for policy-pinned race leaderboards and rollback adjudication."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class BoardStatus:
    """Lifecycle states of a race leaderboard build."""

    # The board build has been opened against a pinned policy snapshot but not finalized.
    IN_FLIGHT = "IN_FLIGHT"
    # The board was finalized under a policy edition that is still valid (active or retained history).
    PUBLISHED = "PUBLISHED"
    # The board's policy edition was invalidated by an emergency rollback; it must never be auto-served.
    QUARANTINED = "QUARANTINED"
    # A quarantined board was recomputed against a valid edition and superseded by a fresh board.
    SUPERSEDED = "SUPERSEDED"


class DeliveryVerdict:
    """Deterministic adjudication verdicts returned when a board is requested."""

    # Serve the board directly: its pinned edition is still valid.
    SERVE = "SERVE"
    # Board invalidated by rollback; serve the most recent still-valid board for the same scope instead.
    FALLBACK_LAST_GOOD = "FALLBACK_LAST_GOOD"
    # Board invalidated and no valid fallback exists; an on-demand recompute was scheduled/executed.
    PENDING_RECOMPUTE = "PENDING_RECOMPUTE"
    # Board invalidated and recomputed; the replacement board carries the verdict.
    RECOMPUTED = "RECOMPUTED"


@dataclass(frozen=True)
class PolicySnapshot:
    """Immutable policy edition snapshot pinned for the whole duration of a board build.

    Every scoring stage (pace, cutoff, fatigue fusion, diversification, quotas) reads parameters
    from this snapshot instead of re-querying the mutable active policy, guaranteeing that a
    version switch landing mid-computation cannot mix parameters across editions.
    """

    edition_id: str
    config_hash: str
    payload: dict[str, Any]

    def stamp(self) -> tuple[str, str]:
        return (self.edition_id, self.config_hash)

    def stamp_label(self) -> str:
        return f"{self.edition_id}:{self.config_hash}"


@dataclass(frozen=True)
class BoardScoreRecord:
    """One ranked row of a board; carries the exact policy stamp that produced its scores."""

    board_id: str
    rank_position: int
    race_id: str
    distance_tier: str
    pace_score: float
    urgency_score: float
    fatigue_score: float
    fused_score: float
    policy_edition: str
    config_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "board_id": self.board_id,
            "rank_position": self.rank_position,
            "race_id": self.race_id,
            "distance_tier": self.distance_tier,
            "pace_score": round(self.pace_score, 6),
            "urgency_score": round(self.urgency_score, 6),
            "fatigue_score": round(self.fatigue_score, 6),
            "fused_score": round(self.fused_score, 6),
            "policy_edition": self.policy_edition,
            "config_hash": self.config_hash,
        }


@dataclass(frozen=True)
class RaceBoard:
    """A persisted race leaderboard whose rows and ordering are bound to one policy edition."""

    board_id: str
    scope_key: str
    status: str
    policy_edition: str
    config_hash: str
    edition_valid: bool
    delivery_verdict: str
    created_at: str
    finalized_at: str | None
    sample_fingerprint: str
    replaced_by_board_id: str | None
    adjudication_reason: str | None
    rows: tuple[BoardScoreRecord, ...] = field(default_factory=tuple)

    def to_dict(self, include_rows: bool = True) -> dict[str, object]:
        payload: dict[str, object] = {
            "board_id": self.board_id,
            "scope_key": self.scope_key,
            "status": self.status,
            "policy_edition": self.policy_edition,
            "config_hash": self.config_hash,
            "edition_valid": self.edition_valid,
            "delivery_verdict": self.delivery_verdict,
            "created_at": self.created_at,
            "finalized_at": self.finalized_at,
            "sample_fingerprint": self.sample_fingerprint,
            "replaced_by_board_id": self.replaced_by_board_id,
            "adjudication_reason": self.adjudication_reason,
        }
        if include_rows:
            payload["rows"] = [row.to_dict() for row in self.rows]
        return payload
