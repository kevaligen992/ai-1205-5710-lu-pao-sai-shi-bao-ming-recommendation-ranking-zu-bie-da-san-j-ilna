"""Sliding-window distance-tier spread and Maximal Marginal Relevance (MMR) reranking."""

from __future__ import annotations

import math
from typing import Sequence

from marathon_race_rank.distance_tier_spread.contracts import (
    DiversificationConfig,
    DiversifiedItem,
    RerankCandidateInput,
)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute safe cosine similarity in [0, 1] for non-empty vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    sim = dot / (norm_a * norm_b)
    return max(-1.0, min(1.0, sim))


def candidate_similarity(left: RerankCandidateInput, right: RerankCandidateInput) -> float:
    """Blend structural tier/organizer/city overlap with feature vector cosine similarity."""
    vec_sim = max(0.0, cosine_similarity(left.feature_vec, right.feature_vec))
    tier_match = 1.0 if left.distance_tier == right.distance_tier else 0.0
    org_match = 1.0 if left.organizer_id == right.organizer_id else 0.0
    city_match = 1.0 if left.city == right.city else 0.0
    if left.feature_vec and right.feature_vec:
        return 0.45 * vec_sim + 0.30 * tier_match + 0.15 * org_match + 0.10 * city_match
    return 0.55 * tier_match + 0.25 * org_match + 0.20 * city_match


def _count_window_tiers(selected: Sequence[RerankCandidateInput], window_size: int) -> dict[str, int]:
    tail = selected[-max(1, window_size - 1) :] if window_size > 1 else []
    counts: dict[str, int] = {}
    for item in tail:
        counts[item.distance_tier] = counts.get(item.distance_tier, 0) + 1
    return counts


def _count_all_tiers(selected: Sequence[RerankCandidateInput]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in selected:
        counts[item.distance_tier] = counts.get(item.distance_tier, 0) + 1
    return counts


def sliding_window_mmr_rerank(
    candidates: Sequence[RerankCandidateInput],
    top_k: int,
    config: DiversificationConfig,
    tier_quotas: dict[str, int] | None = None,
    organizer_caps: dict[str, int] | None = None,
    policy_version: str = "ed-default:0",
) -> list[DiversifiedItem]:
    """Select up to top_k candidates balancing relevance, MMR diversity, and window/quota caps."""
    if not candidates or top_k <= 0:
        return []
    remaining = list(candidates)
    selected_inputs: list[RerankCandidateInput] = []
    results: list[DiversifiedItem] = []
    lam = max(0.0, min(1.0, config.mmr_lambda))
    limit = min(top_k, len(remaining))

    while remaining and len(results) < limit:
        window_counts = _count_window_tiers(selected_inputs, config.window_size)
        total_tier_counts = _count_all_tiers(selected_inputs)
        org_counts: dict[str, int] = {}
        for prev in selected_inputs:
            org_counts[prev.organizer_id] = org_counts.get(prev.organizer_id, 0) + 1

        eligible: list[RerankCandidateInput] = []
        for cand in remaining:
            if organizer_caps and cand.organizer_id in organizer_caps:
                if org_counts.get(cand.organizer_id, 0) >= organizer_caps[cand.organizer_id]:
                    continue
            if tier_quotas and cand.distance_tier in tier_quotas:
                if total_tier_counts.get(cand.distance_tier, 0) >= tier_quotas[cand.distance_tier]:
                    continue
            if window_counts.get(cand.distance_tier, 0) >= config.max_per_tier_in_window:
                continue
            eligible.append(cand)

        window_relaxed = False
        pool = eligible
        if not pool:
            # Relax sliding-window constraint while preserving hard organizer/tier quotas if possible.
            quota_only = [
                cand
                for cand in remaining
                if not (
                    organizer_caps
                    and cand.organizer_id in organizer_caps
                    and org_counts.get(cand.organizer_id, 0) >= organizer_caps[cand.organizer_id]
                )
                and not (
                    tier_quotas
                    and cand.distance_tier in tier_quotas
                    and total_tier_counts.get(cand.distance_tier, 0) >= tier_quotas[cand.distance_tier]
                )
            ]
            if quota_only:
                pool = quota_only
                window_relaxed = True
            else:
                break

        best_cand: RerankCandidateInput | None = None
        best_mmr = -float("inf")
        best_penalty = 0.0

        for cand in pool:
            max_sim = max((candidate_similarity(cand, prev) for prev in selected_inputs), default=0.0)
            tier_freq = window_counts.get(cand.distance_tier, 0) / max(1, config.window_size)
            diversity_penalty = (1.0 - lam) * max_sim + config.window_saturation_penalty * tier_freq
            mmr_score = lam * cand.base_score - diversity_penalty
            if (
                best_cand is None
                or mmr_score > best_mmr + 1e-12
                or (abs(mmr_score - best_mmr) <= 1e-12 and cand.race_id < best_cand.race_id)
            ):
                best_cand = cand
                best_mmr = mmr_score
                best_penalty = diversity_penalty

        if best_cand is None:
            break
        remaining.remove(best_cand)
        selected_inputs.append(best_cand)
        results.append(
            DiversifiedItem(
                race_id=best_cand.race_id,
                distance_tier=best_cand.distance_tier,
                organizer_id=best_cand.organizer_id,
                rank_position=len(results) + 1,
                base_score=best_cand.base_score,
                mmr_score=best_mmr,
                diversity_penalty=best_penalty,
                window_relaxed=window_relaxed,
                policy_version=policy_version,
            )
        )
    return results
