"""Data contracts for empty-set safe ranking metrics and audit ledger records."""

from __future__ import annotations

from dataclasses import dataclass, field


class EvalStatus:
    """Explicit evaluation status codes avoiding silent 0/0 masking."""

    OK = "OK"
    EMPTY_CANDIDATES = "EMPTY_CANDIDATES"
    ZERO_RELEVANT_RACES = "ZERO_RELEVANT_RACES"
    SINGLETON_LIST = "SINGLETON_LIST"


@dataclass(frozen=True)
class RankingMetrics:
    """Offline/online ranking quality and diversity slice evaluation report."""

    ndcg_at_k: float
    mrr: float
    ild: float
    tier_coverage: int
    status_code: str
    empty_query_count: int
    zero_rel_count: int
    k: int

    def to_dict(self) -> dict[str, object]:
        return {
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "mrr": round(self.mrr, 6),
            "ild": round(self.ild, 6),
            "tier_coverage": self.tier_coverage,
            "status_code": self.status_code,
            "empty_query_count": self.empty_query_count,
            "zero_rel_count": self.zero_rel_count,
            "k": self.k,
        }


@dataclass(frozen=True)
class RerankAuditEntry:
    """Immutable rerank execution receipt persisted to SQLite and JSON snapshots."""

    entry_id: str
    run_id: str
    runner_id: str
    edition_id: str
    config_hash: str
    input_count: int
    output_count: int
    ood_rejected_count: int
    closed_cutoff_count: int
    metrics: RankingMetrics
    ranked_race_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "entry_id": self.entry_id,
            "run_id": self.run_id,
            "runner_id": self.runner_id,
            "edition_id": self.edition_id,
            "config_hash": self.config_hash,
            "input_count": self.input_count,
            "output_count": self.output_count,
            "ood_rejected_count": self.ood_rejected_count,
            "closed_cutoff_count": self.closed_cutoff_count,
            "metrics": self.metrics.to_dict(),
            "ranked_race_ids": list(self.ranked_race_ids),
        }
