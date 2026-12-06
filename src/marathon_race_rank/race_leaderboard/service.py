"""Race leaderboard lifecycle, policy-pinned persistence, and emergency-rollback adjudication."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Sequence

from marathon_race_rank.core import RaceSQLiteStore
from marathon_race_rank.race_leaderboard.contracts import (
    BoardScoreRecord,
    BoardStatus,
    DeliveryVerdict,
    PolicySnapshot,
    RaceBoard,
)


def compute_sample_fingerprint(
    runner: dict[str, Any],
    candidates: Sequence[dict[str, Any]],
    now_utc: str,
    top_k: int,
) -> str:
    """Deterministic fingerprint of the exact race sample a board was computed from.

    Recomputing a board from the same sample (against any edition) yields the same fingerprint,
    which is what the pre/post-rollback parity check keys on.
    """
    canonical = json.dumps(
        {
            "runner": runner,
            "candidates": list(candidates),
            "now_utc": now_utc,
            "top_k": int(top_k),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class RaceLeaderboardService:
    """Opens, finalizes, adjudicates, and serves policy-pinned race leaderboards."""

    def __init__(self, store: RaceSQLiteStore) -> None:
        self.store = store

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open_board(self, scope_key: str, snapshot: PolicySnapshot, sample_fingerprint: str) -> str:
        """Open an IN_FLIGHT board pinned to a policy snapshot captured before any scoring."""
        board_id = f"board-{uuid.uuid4().hex[:12]}"
        self.store.insert_race_board(
            board_id=board_id,
            scope_key=scope_key,
            status=BoardStatus.IN_FLIGHT,
            policy_edition=snapshot.edition_id,
            config_hash=snapshot.config_hash,
            sample_fingerprint=sample_fingerprint,
            delivery_verdict=DeliveryVerdict.SERVE,
            edition_valid=self.store.is_edition_valid(snapshot.edition_id),
        )
        return board_id

    def finalize_board(
        self,
        board_id: str,
        rows: Sequence[BoardScoreRecord],
    ) -> RaceBoard:
        """Persist ordered rows and publish the board, or quarantine it if its edition died mid-flight."""
        board = self._require_board(board_id)
        edition_valid = self.store.is_edition_valid(board["policy_edition"])
        self.store.replace_board_rows(
            board_id,
            [row.to_dict() for row in rows],
        )
        if edition_valid:
            self.store.finalize_race_board(
                board_id,
                status=BoardStatus.PUBLISHED,
                delivery_verdict=DeliveryVerdict.SERVE,
                edition_valid=True,
                adjudication_reason=None,
            )
        else:
            # The edition was invalidated by an emergency rollback while the board was computing.
            self.store.finalize_race_board(
                board_id,
                status=BoardStatus.QUARANTINED,
                delivery_verdict=DeliveryVerdict.FALLBACK_LAST_GOOD,
                edition_valid=False,
                adjudication_reason=(
                    f"Policy edition '{board['policy_edition']}' invalidated by emergency rollback "
                    "before board finalization; board retained for audit but never auto-served."
                ),
            )
        return self.get_board(board_id)  # type: ignore[return-value]

    def mark_superseded(self, board_id: str, replacement_board_id: str) -> None:
        """Link a quarantined board to its valid recomputed replacement."""
        self.store.update_board_delivery(
            board_id=board_id,
            status=BoardStatus.SUPERSEDED,
            delivery_verdict=DeliveryVerdict.RECOMPUTED,
            edition_valid=False,
            adjudication_reason=(
                f"Recomputed as board '{replacement_board_id}' against a valid policy edition."
            ),
            replaced_by_board_id=replacement_board_id,
        )

    # ------------------------------------------------------------------
    # Emergency rollback adjudication
    # ------------------------------------------------------------------

    def adjudicate_rollback(self, invalidated_editions: Sequence[str]) -> dict[str, Any]:
        """Rule how boards open/published under invalidated editions are delivered.

        Ruling (deliberately no bulk recompute of every in-flight board, which would delay
        near-cutoff queries):

        * PUBLISHED / IN_FLIGHT boards pinned to an invalidated edition are QUARANTINED and are
          never auto-served. Their computation is allowed to finish (IN_FLIGHT rows are retained
          for audit) but the result is poisoned, not shipped.
        * Queries against a quarantined scope are served from the newest still-valid board for
          that scope (FALLBACK_LAST_GOOD), avoiding any recompute on the critical path.
        * Only when no valid fallback exists does a query trigger an on-demand single-board
          recompute (PENDING_RECOMPUTE), so cost is paid lazily per query rather than up front.
        """
        quarantined: list[str] = []
        in_flight: list[str] = []
        fallback_ready: list[str] = []
        recompute_pending: list[str] = []

        for edition in dict.fromkeys(invalidated_editions):
            for board in self.store.list_boards_for_edition(edition):
                board_id = str(board["board_id"])
                scope_key = str(board["scope_key"])
                reason = (
                    f"Emergency rollback invalidated policy edition '{edition}'; "
                    f"board '{board_id}' poisoned and withheld from delivery."
                )
                self.store.update_board_delivery(
                    board_id=board_id,
                    status=BoardStatus.QUARANTINED,
                    delivery_verdict=DeliveryVerdict.FALLBACK_LAST_GOOD,
                    edition_valid=False,
                    adjudication_reason=reason,
                )
                quarantined.append(board_id)
                if board["status"] == BoardStatus.IN_FLIGHT:
                    in_flight.append(board_id)
                if self.store.latest_deliverable_board(scope_key, include_rows=False) is not None:
                    fallback_ready.append(board_id)
                else:
                    recompute_pending.append(board_id)

        return {
            "ruling": "QUARANTINE_INVALID_EDITION_BOARDS",
            "invalidated_editions": list(dict.fromkeys(invalidated_editions)),
            "quarantined_board_ids": quarantined,
            "in_flight_board_ids": in_flight,
            "fallback_ready_board_ids": fallback_ready,
            "recompute_pending_board_ids": recompute_pending,
            "policy": (
                "Invalid-edition boards are never auto-served. Near-cutoff queries read the newest "
                "still-valid board for the scope; only scopes without a fallback trigger an on-demand "
                "single-board recompute."
            ),
        }

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_board(self, board_id: str) -> RaceBoard | None:
        raw = self.store.get_race_board(board_id, include_rows=True)
        return self._to_contract(raw) if raw is not None else None

    def list_boards(
        self,
        scope_key: str | None = None,
        policy_edition: str | None = None,
        include_rows: bool = False,
        limit: int = 50,
    ) -> list[RaceBoard]:
        raw_boards = self.store.list_race_boards(
            scope_key=scope_key,
            policy_edition=policy_edition,
            include_rows=include_rows,
            limit=limit,
        )
        return [self._to_contract(raw) for raw in raw_boards]

    def request_board(
        self,
        board_id: str,
        recompute_callback=None,
    ) -> dict[str, Any]:
        """Adjudicate a delivery request for one board and return the board the caller may serve.

        ``recompute_callback(scope_key, sample_fingerprint) -> RaceBoard`` is invoked only when the
        requested board is invalid and no valid fallback exists, keeping recompute off the critical
        path for scopes that still have a good board.
        """
        board = self._require_board(board_id)
        if board["edition_valid"] and board["status"] == BoardStatus.PUBLISHED:
            return {
                "verdict": DeliveryVerdict.SERVE,
                "served_board": self._to_contract(board).to_dict(),
                "requested_board_id": board_id,
            }

        fallback = self.store.latest_deliverable_board(str(board["scope_key"]), include_rows=True)
        if fallback is not None:
            return {
                "verdict": DeliveryVerdict.FALLBACK_LAST_GOOD,
                "served_board": self._to_contract(fallback).to_dict(),
                "requested_board_id": board_id,
                "reason": board["adjudication_reason"],
            }

        if recompute_callback is None:
            return {
                "verdict": DeliveryVerdict.PENDING_RECOMPUTE,
                "served_board": None,
                "requested_board_id": board_id,
                "reason": board["adjudication_reason"],
            }

        replacement = recompute_callback(str(board["scope_key"]), str(board["sample_fingerprint"]))
        if replacement is None:
            # Callback could not rebuild (e.g. sample inputs unavailable): leave board pending.
            return {
                "verdict": DeliveryVerdict.PENDING_RECOMPUTE,
                "served_board": None,
                "requested_board_id": board_id,
                "reason": board["adjudication_reason"],
            }
        self.mark_superseded(board_id, replacement.board_id)
        return {
            "verdict": DeliveryVerdict.RECOMPUTED,
            "served_board": replacement.to_dict(),
            "requested_board_id": board_id,
            "reason": board["adjudication_reason"],
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _require_board(self, board_id: str) -> dict[str, Any]:
        board = self.store.get_race_board(board_id, include_rows=False)
        if board is None:
            raise KeyError(f"Unknown race board_id: {board_id}")
        return board

    @staticmethod
    def _to_contract(raw: dict[str, Any]) -> RaceBoard:
        rows = tuple(
            BoardScoreRecord(
                board_id=str(r["board_id"]),
                rank_position=int(r["rank_position"]),
                race_id=str(r["race_id"]),
                distance_tier=str(r["distance_tier"]),
                pace_score=float(r["pace_score"]),
                urgency_score=float(r["urgency_score"]),
                fatigue_score=float(r["fatigue_score"]),
                fused_score=float(r["fused_score"]),
                policy_edition=str(r["policy_edition"]),
                config_hash=str(r["config_hash"]),
            )
            for r in raw.get("rows", [])
        )
        return RaceBoard(
            board_id=str(raw["board_id"]),
            scope_key=str(raw["scope_key"]),
            status=str(raw["status"]),
            policy_edition=str(raw["policy_edition"]),
            config_hash=str(raw["config_hash"]),
            edition_valid=bool(raw["edition_valid"]),
            delivery_verdict=str(raw["delivery_verdict"]),
            created_at=str(raw["created_at"]),
            finalized_at=raw["finalized_at"],
            sample_fingerprint=str(raw["sample_fingerprint"]),
            replaced_by_board_id=raw["replaced_by_board_id"],
            adjudication_reason=raw["adjudication_reason"],
            rows=rows,
        )


def snapshot_from_active(store: RaceSQLiteStore) -> PolicySnapshot:
    """Capture the active policy edition as an immutable snapshot for one board build."""
    active = store.get_active_policy()
    if active is None:
        raise ValueError("No active policy edition; seed the policy before building a board.")
    return PolicySnapshot(
        edition_id=str(active["edition_id"]),
        config_hash=str(active["config_hash"]),
        payload=dict(active["payload"]),
    )


def snapshot_from_edition(store: RaceSQLiteStore, edition_id: str) -> PolicySnapshot:
    """Load a specific stored edition as an immutable snapshot (used by recompute)."""
    with store._connect() as conn:  # noqa: SLF001 - same-package persistence read
        row = conn.execute(
            "SELECT edition_id, config_hash, payload_json FROM policy_versions WHERE edition_id = ?;",
            (edition_id,),
        ).fetchone()
    if row is None:
        raise KeyError(f"Unknown policy edition_id: {edition_id}")
    return PolicySnapshot(
        edition_id=str(row["edition_id"]),
        config_hash=str(row["config_hash"]),
        payload=json.loads(row["payload_json"]),
    )


def assert_board_pins_single_edition(rows: Sequence[BoardScoreRecord], snapshot: PolicySnapshot) -> None:
    """Invariant guard: every score row of a board must carry the same policy stamp."""
    if not rows:
        return
    stamps = {(r.policy_edition, r.config_hash) for r in rows}
    expected = {snapshot.stamp()}
    if stamps != expected:
        raise ValueError(
            f"Board mixes policy editions: rows={sorted(stamps)} expected={sorted(expected)}; "
            "pace and fatigue scores must come from the same policy edition."
        )


__all__ = [
    "BoardScoreRecord",
    "BoardStatus",
    "DeliveryVerdict",
    "PolicySnapshot",
    "RaceBoard",
    "RaceLeaderboardService",
    "assert_board_pins_single_edition",
    "compute_sample_fingerprint",
    "snapshot_from_active",
    "snapshot_from_edition",
]
