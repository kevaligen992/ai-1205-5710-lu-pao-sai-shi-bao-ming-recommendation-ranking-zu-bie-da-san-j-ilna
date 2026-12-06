"""Data contracts for sliding-window distance-tier diversification and MMR reranking."""

from __future__ import annotations

from dataclasses import dataclass, field


DISTANCE_TIERS = ("Full 42k", "Half 21k", "10k", "Trail 50k")


@dataclass(frozen=True)
class DiversificationConfig:
    """Sliding-window cap and Maximal Marginal Relevance trade-off parameters."""

    window_size: int = 4
    max_per_tier_in_window: int = 2
    mmr_lambda: float = 0.68
    window_saturation_penalty: float = 0.35


@dataclass(frozen=True)
class RerankCandidateInput:
    """Candidate record entering sliding-window tier diversification."""

    race_id: str
    distance_tier: str
    organizer_id: str
    city: str
    base_score: float
    feature_vec: tuple[float, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class DiversifiedItem:
    """Diversified output slot with MMR decomposition and active window counts."""

    race_id: str
    distance_tier: str
    organizer_id: str
    rank_position: int
    base_score: float
    mmr_score: float
    diversity_penalty: float
    window_relaxed: bool
    policy_version: str

    def to_dict(self) -> dict[str, object]:
        return {
            "race_id": self.race_id,
            "distance_tier": self.distance_tier,
            "organizer_id": self.organizer_id,
            "rank_position": self.rank_position,
            "base_score": round(self.base_score, 6),
            "mmr_score": round(self.mmr_score, 6),
            "diversity_penalty": round(self.diversity_penalty, 6),
            "window_relaxed": self.window_relaxed,
            "policy_version": self.policy_version,
        }
