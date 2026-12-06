"""Independent sliding-window diversification and MMR tests for distance_tier_spread."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from marathon_race_rank.core import RaceSQLiteStore
from marathon_race_rank.distance_tier_spread import (
    DistanceTierSpreadService,
    DiversificationConfig,
    RerankCandidateInput,
)
from marathon_race_rank.distance_tier_spread.sliding_diversifier import (
    cosine_similarity,
    sliding_window_mmr_rerank,
)


class TestDistanceTierSpread(unittest.TestCase):
    def test_sliding_window_prevents_tier_monopoly(self) -> None:
        """Sliding window caps consecutive same-tier races inside window_size."""
        cands = [
            RerankCandidateInput(f"full-{i}", "Full 42k", f"org_{i}", f"City{i}", 1.0 - 0.02 * i, (1.0, 0.1, 0.2))
            for i in range(5)
        ] + [
            RerankCandidateInput("half-1", "Half 21k", "org_h1", "Suzhou", 0.85, (0.5, 0.1, 0.8)),
            RerankCandidateInput("tenk-1", "10k", "org_t1", "Beijing", 0.80, (0.2, 0.1, 0.9)),
            RerankCandidateInput("trail-1", "Trail 50k", "org_tr1", "Huzhou", 0.78, (1.1, 0.9, 0.3)),
        ]
        cfg = DiversificationConfig(window_size=4, max_per_tier_in_window=2, mmr_lambda=0.68)
        ranked = sliding_window_mmr_rerank(cands, top_k=6, config=cfg)
        self.assertEqual(len(ranked), 6)

        first_four_tiers = [item.distance_tier for item in ranked[:4]]
        self.assertLessEqual(first_four_tiers.count("Full 42k"), 2)
        self.assertGreaterEqual(len(set(first_four_tiers)), 2)

    def test_organizer_and_tier_quotas_enforced(self) -> None:
        """Hard tier quotas and organizer caps bound total appearances in slate."""
        cands = [
            RerankCandidateInput("r1", "Full 42k", "org_a", "Shanghai", 0.99, (1.0, 0.0)),
            RerankCandidateInput("r2", "Full 42k", "org_a", "Hangzhou", 0.97, (0.95, 0.05)),
            RerankCandidateInput("r3", "Full 42k", "org_b", "Wuxi", 0.95, (0.90, 0.10)),
            RerankCandidateInput("r4", "Half 21k", "org_c", "Suzhou", 0.88, (0.4, 0.9)),
            RerankCandidateInput("r5", "10k", "org_d", "Nanjing", 0.82, (0.1, 0.95)),
        ]
        svc = DistanceTierSpreadService()
        ranked = svc.rerank(
            cands,
            top_k=4,
            tier_quotas={"Full 42k": 2, "Half 21k": 1, "10k": 1},
            organizer_caps={"org_a": 1},
        )
        tiers = [r.distance_tier for r in ranked]
        orgs = [r.organizer_id for r in ranked]
        self.assertLessEqual(tiers.count("Full 42k"), 2)
        self.assertLessEqual(orgs.count("org_a"), 1)

    def test_graceful_window_relaxation_when_single_tier_only(self) -> None:
        """When only one distance tier exists, window relaxes gracefully instead of truncating."""
        cands = [
            RerankCandidateInput(f"f-{i}", "Full 42k", f"org_{i}", f"C{i}", 0.9 - 0.05 * i, (1.0, 0.1 * i))
            for i in range(4)
        ]
        cfg = DiversificationConfig(window_size=4, max_per_tier_in_window=1, mmr_lambda=0.7)
        ranked = sliding_window_mmr_rerank(cands, top_k=4, config=cfg)
        self.assertEqual(len(ranked), 4)
        self.assertTrue(any(item.window_relaxed for item in ranked))

    def test_cosine_similarity_zero_norm_safe(self) -> None:
        """Zero-norm or mismatched-dimension vectors return 0.0 safely."""
        self.assertEqual(cosine_similarity((0.0, 0.0), (1.0, 2.0)), 0.0)
        self.assertEqual(cosine_similarity((1.0,), (1.0, 2.0)), 0.0)
        self.assertAlmostEqual(cosine_similarity((3.0, 4.0), (6.0, 8.0)), 1.0, places=6)

    def test_cache_invalidation_on_mmr_lambda_policy_update(self) -> None:
        """Changing mmr_lambda via policy edition flushes distance_tier_spread cache."""
        with tempfile.TemporaryDirectory() as tmp:
            store = RaceSQLiteStore(
                db_path=Path(tmp) / "spread.sqlite3",
                initial_policy={"edition_id": "ed-s1", "mmr_lambda": 0.98, "sliding_window_size": 4, "max_per_tier_in_window": 2},
            )
            svc = DistanceTierSpreadService(store=store)
            cands = [
                RerankCandidateInput("a1", "Full 42k", "o1", "SH", 0.95, (1.0, 0.0)),
                RerankCandidateInput("a2", "Full 42k", "o2", "SH", 0.94, (0.99, 0.05)),
                RerankCandidateInput("b1", "Half 21k", "o3", "SZ", 0.65, (0.0, 1.0)),
            ]
            res1 = svc.rerank(cands, top_k=3)
            store.save_policy_edition(
                "ed-s2",
                {"mmr_lambda": 0.25, "sliding_window_size": 4, "max_per_tier_in_window": 2},
                activate=True,
            )
            res2 = svc.rerank(cands, top_k=3)
            self.assertEqual(svc.invalidation_count, 2)
            self.assertNotEqual(res1[0].policy_version, res2[0].policy_version)
            self.assertEqual(res1[1].race_id, "a2")
            self.assertEqual(res2[1].race_id, "b1")

    def test_empty_or_zero_topk_returns_empty(self) -> None:
        """Empty candidate pool or non-positive top_k yields empty list."""
        svc = DistanceTierSpreadService()
        self.assertEqual(svc.rerank([], top_k=5), [])
        self.assertEqual(
            svc.rerank([RerankCandidateInput("r1", "10k", "o1", "BJ", 0.5)], top_k=0),
            [],
        )
