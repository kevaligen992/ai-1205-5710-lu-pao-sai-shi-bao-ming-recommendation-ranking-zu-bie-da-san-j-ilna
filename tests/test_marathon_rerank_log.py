"""Independent empty-set safe metric and audit ledger tests for marathon_rerank_log."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from marathon_race_rank.core import RaceSQLiteStore
from marathon_race_rank.marathon_rerank_log import (
    EvalStatus,
    MarathonRerankLogService,
)
from marathon_race_rank.marathon_rerank_log.rerank_ledger import (
    aggregate_slice_metrics,
    compute_safe_ild,
    compute_safe_mrr,
    compute_safe_ndcg,
)


class TestMarathonRerankLog(unittest.TestCase):
    def test_empty_candidate_list_safe_ndcg_mrr_ild(self) -> None:
        """Empty candidate set returns 0.0 and EMPTY_CANDIDATES without ZeroDivisionError."""
        ndcg, n_stat = compute_safe_ndcg([], {"r1": 3.0}, k=10)
        mrr, m_stat = compute_safe_mrr([], {"r1": 3.0}, k=10)
        ild, i_stat = compute_safe_ild([])
        self.assertEqual(ndcg, 0.0)
        self.assertEqual(n_stat, EvalStatus.EMPTY_CANDIDATES)
        self.assertEqual(mrr, 0.0)
        self.assertEqual(m_stat, EvalStatus.EMPTY_CANDIDATES)
        self.assertEqual(ild, 0.0)
        self.assertEqual(i_stat, EvalStatus.EMPTY_CANDIDATES)

    def test_zero_relevant_races_safe_ndcg_no_div_zero(self) -> None:
        """Non-empty slate with all zero relevances returns ZERO_RELEVANT_RACES safely."""
        ndcg, n_stat = compute_safe_ndcg(["r1", "r2"], {"r1": 0.0, "r2": 0.0}, k=5)
        mrr, m_stat = compute_safe_mrr(["r1", "r2"], {"r1": 0.0, "r2": 0.0}, k=5)
        self.assertEqual(ndcg, 0.0)
        self.assertEqual(n_stat, EvalStatus.ZERO_RELEVANT_RACES)
        self.assertEqual(mrr, 0.0)
        self.assertEqual(m_stat, EvalStatus.ZERO_RELEVANT_RACES)

    def test_singleton_list_ild_safe(self) -> None:
        """Single-item list returns 0.0 ILD with SINGLETON_LIST status."""
        ild, status = compute_safe_ild([(1.0, 0.5, 0.2)])
        self.assertEqual(ild, 0.0)
        self.assertEqual(status, EvalStatus.SINGLETON_LIST)

    def test_slice_aggregation_tracks_empty_and_zero_rel_counts(self) -> None:
        """Mixed slice aggregation tracks empty_query_count and zero_rel_count accurately."""
        metrics = aggregate_slice_metrics(
            [
                (["r1", "r2"], {"r1": 3.0, "r2": 1.0}, [(1.0, 0.0), (0.0, 1.0)], ["Full 42k", "Half 21k"]),
                ([], {"r1": 3.0}, [], []),
                (["r3", "r4"], {"r3": 0.0, "r4": 0.0}, [(1.0, 0.0), (1.0, 0.0)], ["10k"]),
            ],
            k=5,
        )
        self.assertEqual(metrics.empty_query_count, 1)
        self.assertEqual(metrics.zero_rel_count, 1)
        self.assertAlmostEqual(metrics.ndcg_at_k, 1.0, places=6)
        self.assertAlmostEqual(metrics.ild, 0.5, places=6)
        self.assertEqual(metrics.tier_coverage, 3)

    def test_perfect_vs_inverted_ndcg_ordering(self) -> None:
        """Perfect ranking yields NDCG=1.0 while inverted ranking yields lower NDCG."""
        rel = {"a": 3.0, "b": 2.0, "c": 1.0}
        perfect, _ = compute_safe_ndcg(["a", "b", "c"], rel, k=3)
        inverted, _ = compute_safe_ndcg(["c", "b", "a"], rel, k=3)
        self.assertAlmostEqual(perfect, 1.0, places=6)
        self.assertLess(inverted, perfect)

    def test_sqlite_ledger_persistence_and_atomic_snapshot(self) -> None:
        """Audit entries and atomic JSON snapshots round-trip cleanly via SQLite WAL."""
        with tempfile.TemporaryDirectory() as tmp:
            store = RaceSQLiteStore(db_path=Path(tmp) / "ledger.sqlite3")
            svc = MarathonRerankLogService(store=store)
            metrics = svc.evaluate_single(
                ["r1", "r2"],
                {"r1": 3.0, "r2": 1.0},
                [(1.0, 0.0), (0.0, 1.0)],
                ["Full 42k", "Half 21k"],
            )
            entry = svc.record_rerank_run(
                run_id="run-001",
                runner_id="runner-1",
                edition_id="ed-1",
                config_hash="abc123",
                input_count=4,
                output_count=2,
                ood_rejected_count=1,
                closed_cutoff_count=1,
                metrics=metrics,
                ranked_race_ids=["r1", "r2"],
            )
            runs = svc.list_recent_runs(limit=5)
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["entry_id"], entry.entry_id)

            snap_path = svc.write_snapshot(Path(tmp) / "audit_snapshot.json")
            snap_data = json.loads(snap_path.read_text(encoding="utf-8"))
            self.assertEqual(len(snap_data["rerank_runs"]), 1)
