"""Empty-candidate-set safe NDCG@K, MRR, and Intra-List Diversity (ILD) metrics."""

from __future__ import annotations

import math
from typing import Sequence

from marathon_race_rank.marathon_rerank_log.contracts import EvalStatus, RankingMetrics


def compute_dcg(relevances: Sequence[float], k: int) -> float:
    """Compute Discounted Cumulative Gain at rank cutoff k."""
    if k <= 0 or not relevances:
        return 0.0
    total = 0.0
    for idx, rel in enumerate(relevances[:k]):
        if rel > 0.0:
            total += (math.pow(2.0, float(rel)) - 1.0) / math.log2(idx + 2.0)
    return total


def compute_safe_ndcg(
    ranked_ids: Sequence[str],
    relevance_map: dict[str, float],
    k: int = 10,
) -> tuple[float, str]:
    """Compute NDCG@K with explicit handling of empty candidates and zero-relevant pools."""
    if not ranked_ids or k <= 0:
        return 0.0, EvalStatus.EMPTY_CANDIDATES
    positive_rels = sorted((float(v) for v in relevance_map.values() if float(v) > 0.0), reverse=True)
    if not positive_rels:
        return 0.0, EvalStatus.ZERO_RELEVANT_RACES
    idcg = compute_dcg(positive_rels, k=k)
    if idcg <= 1e-12:
        return 0.0, EvalStatus.ZERO_RELEVANT_RACES
    actual_rels = [float(relevance_map.get(rid, 0.0)) for rid in ranked_ids[:k]]
    dcg = compute_dcg(actual_rels, k=k)
    return min(1.0, max(0.0, dcg / idcg)), EvalStatus.OK


def compute_safe_mrr(
    ranked_ids: Sequence[str],
    relevance_map: dict[str, float],
    k: int = 10,
) -> tuple[float, str]:
    """Compute Mean Reciprocal Rank@K safely without ZeroDivisionError."""
    if not ranked_ids or k <= 0:
        return 0.0, EvalStatus.EMPTY_CANDIDATES
    has_any_rel = any(float(v) > 0.0 for v in relevance_map.values())
    if not has_any_rel:
        return 0.0, EvalStatus.ZERO_RELEVANT_RACES
    for idx, rid in enumerate(ranked_ids[:k], start=1):
        if float(relevance_map.get(rid, 0.0)) > 0.0:
            return 1.0 / idx, EvalStatus.OK
    return 0.0, EvalStatus.OK


def _cosine_distance(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    nb = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    sim = max(-1.0, min(1.0, dot / (na * nb)))
    return max(0.0, 1.0 - sim)


def compute_safe_ild(feature_vectors: Sequence[Sequence[float]]) -> tuple[float, str]:
    """Compute Intra-List Diversity safely for 0-item and 1-item lists."""
    n = len(feature_vectors)
    if n == 0:
        return 0.0, EvalStatus.EMPTY_CANDIDATES
    if n == 1:
        return 0.0, EvalStatus.SINGLETON_LIST
    pair_count = 0
    dist_sum = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dist_sum += _cosine_distance(feature_vectors[i], feature_vectors[j])
            pair_count += 1
    if pair_count == 0:
        return 0.0, EvalStatus.SINGLETON_LIST
    return dist_sum / pair_count, EvalStatus.OK


def aggregate_slice_metrics(
    query_evals: Sequence[tuple[Sequence[str], dict[str, float], Sequence[Sequence[float]], Sequence[str]]],
    k: int = 10,
) -> RankingMetrics:
    """Aggregate NDCG/MRR/ILD across slices while explicitly counting empty and zero-rel queries."""
    if not query_evals:
        return RankingMetrics(
            ndcg_at_k=0.0,
            mrr=0.0,
            ild=0.0,
            tier_coverage=0,
            status_code=EvalStatus.EMPTY_CANDIDATES,
            empty_query_count=1,
            zero_rel_count=0,
            k=k,
        )

    ndcg_vals: list[float] = []
    mrr_vals: list[float] = []
    ild_vals: list[float] = []
    tiers: set[str] = set()
    empty_count = 0
    zero_rel_count = 0
    last_status = EvalStatus.OK

    for ranked_ids, rel_map, feat_vecs, tier_list in query_evals:
        ndcg, n_status = compute_safe_ndcg(ranked_ids, rel_map, k=k)
        mrr, _ = compute_safe_mrr(ranked_ids, rel_map, k=k)
        ild, i_status = compute_safe_ild(feat_vecs)
        tiers.update(t for t in tier_list if t)

        if n_status == EvalStatus.EMPTY_CANDIDATES:
            empty_count += 1
            last_status = EvalStatus.EMPTY_CANDIDATES
        elif n_status == EvalStatus.ZERO_RELEVANT_RACES:
            zero_rel_count += 1
            last_status = EvalStatus.ZERO_RELEVANT_RACES
        else:
            ndcg_vals.append(ndcg)
            mrr_vals.append(mrr)

        if i_status == EvalStatus.OK:
            ild_vals.append(ild)
        elif last_status == EvalStatus.OK and i_status == EvalStatus.SINGLETON_LIST:
            last_status = EvalStatus.SINGLETON_LIST

    mean_ndcg = sum(ndcg_vals) / len(ndcg_vals) if ndcg_vals else 0.0
    mean_mrr = sum(mrr_vals) / len(mrr_vals) if mrr_vals else 0.0
    mean_ild = sum(ild_vals) / len(ild_vals) if ild_vals else 0.0
    overall_status = EvalStatus.OK if ndcg_vals else last_status
    return RankingMetrics(
        ndcg_at_k=mean_ndcg,
        mrr=mean_mrr,
        ild=mean_ild,
        tier_coverage=len(tiers),
        status_code=overall_status,
        empty_query_count=empty_count,
        zero_rel_count=zero_rel_count,
        k=k,
    )
