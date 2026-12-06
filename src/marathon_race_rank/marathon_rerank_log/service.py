"""Audit ledger service for rerank runs, policy change events, and safe slice evaluation."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Sequence

from marathon_race_rank.core import RaceSQLiteStore, atomic_write_json
from marathon_race_rank.marathon_rerank_log.contracts import (
    RankingMetrics,
    RerankAuditEntry,
)
from marathon_race_rank.marathon_rerank_log.rerank_ledger import (
    aggregate_slice_metrics,
    compute_safe_ild,
    compute_safe_mrr,
    compute_safe_ndcg,
)


class MarathonRerankLogService:
    """Records rerank runs, safe metrics, and policy transition events to SQLite WAL."""

    def __init__(self, store: RaceSQLiteStore) -> None:
        self.store = store

    def evaluate_single(
        self,
        ranked_ids: Sequence[str],
        relevance_map: dict[str, float],
        feature_vectors: Sequence[Sequence[float]],
        tiers: Sequence[str],
        k: int = 10,
    ) -> RankingMetrics:
        """Evaluate a single reranked slate safely without 0/0 crashes."""
        return aggregate_slice_metrics([(ranked_ids, relevance_map, feature_vectors, tiers)], k=k)

    def evaluate_slices(
        self,
        query_evals: Sequence[tuple[Sequence[str], dict[str, float], Sequence[Sequence[float]], Sequence[str]]],
        k: int = 10,
    ) -> RankingMetrics:
        """Evaluate multiple query slices with explicit empty and zero-relevant counters."""
        return aggregate_slice_metrics(query_evals, k=k)

    def record_rerank_run(
        self,
        run_id: str,
        runner_id: str,
        edition_id: str,
        config_hash: str,
        input_count: int,
        output_count: int,
        ood_rejected_count: int,
        closed_cutoff_count: int,
        metrics: RankingMetrics,
        ranked_race_ids: Sequence[str],
    ) -> RerankAuditEntry:
        """Persist a rerank execution receipt to SQLite and return the immutable audit record."""
        entry_id = f"rr-{uuid.uuid4().hex[:12]}"
        entry = RerankAuditEntry(
            entry_id=entry_id,
            run_id=run_id,
            runner_id=runner_id,
            edition_id=edition_id,
            config_hash=config_hash,
            input_count=input_count,
            output_count=output_count,
            ood_rejected_count=ood_rejected_count,
            closed_cutoff_count=closed_cutoff_count,
            metrics=metrics,
            ranked_race_ids=tuple(ranked_race_ids),
        )
        self.store.append_rerank_run(
            entry_id=entry_id,
            run_id=run_id,
            runner_id=runner_id,
            edition_id=edition_id,
            config_hash=config_hash,
            status_code=metrics.status_code,
            summary=entry.to_dict(),
        )
        return entry

    def log_policy_transition(
        self,
        event_type: str,
        edition_id: str,
        config_hash: str,
        detail: dict[str, Any],
    ) -> str:
        """Append a policy publish/rollback/invalidation event to the version ledger."""
        event_id = f"ve-{uuid.uuid4().hex[:12]}"
        self.store.append_version_event(
            event_id=event_id,
            event_type=event_type,
            edition_id=edition_id,
            config_hash=config_hash,
            detail=detail,
        )
        return event_id

    def list_recent_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Query recent rerank audit records from SQLite."""
        return self.store.list_rerank_runs(limit=limit)

    def list_version_events(self, limit: int = 20) -> list[dict[str, Any]]:
        """Query recent policy transition events from SQLite."""
        return self.store.list_version_events(limit=limit)

    def write_snapshot(self, output_path: str | Path, limit: int = 50) -> Path:
        """Write an atomic JSON snapshot of recent audit runs and version events."""
        payload = {
            "rerank_runs": self.list_recent_runs(limit=limit),
            "version_events": self.list_version_events(limit=limit),
        }
        return atomic_write_json(output_path, payload)

    @staticmethod
    def safe_ndcg_ild(
        ranked_ids: Sequence[str],
        relevance_map: dict[str, float],
        feature_vectors: Sequence[Sequence[float]],
        k: int = 10,
    ) -> dict[str, object]:
        ndcg, n_status = compute_safe_ndcg(ranked_ids, relevance_map, k=k)
        mrr, _ = compute_safe_mrr(ranked_ids, relevance_map, k=k)
        ild, i_status = compute_safe_ild(feature_vectors)
        return {
            "ndcg_at_k": ndcg,
            "mrr": mrr,
            "ild": ild,
            "ndcg_status": n_status,
            "ild_status": i_status,
        }
