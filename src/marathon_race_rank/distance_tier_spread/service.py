"""Policy-version-aware distance-tier sliding diversification service."""

from __future__ import annotations

from typing import Sequence

from marathon_race_rank.core import RaceSQLiteStore, compute_config_hash
from marathon_race_rank.distance_tier_spread.contracts import (
    DiversificationConfig,
    DiversifiedItem,
    RerankCandidateInput,
)
from marathon_race_rank.distance_tier_spread.sliding_diversifier import sliding_window_mmr_rerank
from marathon_race_rank.race_leaderboard.contracts import PolicySnapshot


def diversification_config_from_snapshot(snapshot: PolicySnapshot) -> DiversificationConfig:
    """Build DiversificationConfig exclusively from one pinned policy edition payload."""
    payload = snapshot.payload
    return DiversificationConfig(
        window_size=int(payload.get("sliding_window_size", 4)),
        max_per_tier_in_window=int(payload.get("max_per_tier_in_window", 2)),
        mmr_lambda=float(payload.get("mmr_lambda", 0.68)),
    )


class DistanceTierSpreadService:
    """Diversifies top-K race slots across distance tiers using sliding windows and MMR."""

    MODULE_NAME = "distance_tier_spread"

    def __init__(
        self,
        store: RaceSQLiteStore | None = None,
        config: DiversificationConfig | None = None,
    ) -> None:
        self.store = store
        self.config = config or DiversificationConfig()
        self._active_stamp: tuple[str, str] = ("ed-default", "0")
        self._cache: dict[tuple[str, str, int, str], list[DiversifiedItem]] = {}
        self.invalidation_count: int = 0
        self.sync_policy_from_store()

    def sync_policy_from_store(self) -> tuple[str, str]:
        """Refresh diversification settings and clear cache when store policy edition changes."""
        if self.store is None:
            return self._active_stamp
        active = self.store.get_active_policy()
        if active is None:
            return self._active_stamp
        stamp = (str(active["edition_id"]), str(active["config_hash"]))
        if stamp != self._active_stamp:
            payload = active.get("payload", {})
            self.config = DiversificationConfig(
                window_size=int(payload.get("sliding_window_size", self.config.window_size)),
                max_per_tier_in_window=int(
                    payload.get("max_per_tier_in_window", self.config.max_per_tier_in_window)
                ),
                mmr_lambda=float(payload.get("mmr_lambda", self.config.mmr_lambda)),
                window_saturation_penalty=self.config.window_saturation_penalty,
            )
            self.invalidate_cache(stamp[0], stamp[1])
        return self._active_stamp

    def invalidate_cache(
        self,
        edition_id: str,
        config_hash: str,
        new_config: DiversificationConfig | None = None,
    ) -> None:
        """Invalidate cached diversified slates and record new policy epoch."""
        if new_config is not None:
            self.config = new_config
        self._cache.clear()
        self._active_stamp = (edition_id, config_hash)
        self.invalidation_count += 1
        if self.store is not None:
            self.store.record_cache_epoch(self.MODULE_NAME, edition_id, config_hash)

    def rerank(
        self,
        candidates: Sequence[RerankCandidateInput],
        top_k: int = 10,
        tier_quotas: dict[str, int] | None = None,
        organizer_caps: dict[str, int] | None = None,
        pinned_snapshot: PolicySnapshot | None = None,
    ) -> list[DiversifiedItem]:
        """Diversify candidates with policy-version caching and sliding-window spread.

        A supplied ``pinned_snapshot`` bypasses the mutable active policy and shared cache so a
        board build keeps one MMR configuration from start to finish.
        """
        if not candidates or top_k <= 0:
            return []
        if pinned_snapshot is None:
            self.sync_policy_from_store()
            edition_id, config_hash = self._active_stamp
            config = self.config
        else:
            edition_id, config_hash = pinned_snapshot.stamp()
            config = diversification_config_from_snapshot(pinned_snapshot)
        sig = compute_config_hash(
            {
                "ids": [(c.race_id, round(c.base_score, 6), c.distance_tier) for c in candidates],
                "tier_quotas": tier_quotas or {},
                "org_caps": organizer_caps or {},
            }
        )
        cache_key = (edition_id, config_hash, top_k, sig)
        if pinned_snapshot is None and cache_key in self._cache:
            return list(self._cache[cache_key])
        items = sliding_window_mmr_rerank(
            candidates=candidates,
            top_k=top_k,
            config=config,
            tier_quotas=tier_quotas,
            organizer_caps=organizer_caps,
            policy_version=f"{edition_id}:{config_hash}",
        )
        if pinned_snapshot is None:
            self._cache[cache_key] = list(items)
        return items
