"""Public service for scale-invariant multi-channel score fusion and fatigue guarding."""

from __future__ import annotations

from typing import Sequence

from marathon_race_rank.core import RaceSQLiteStore
from marathon_race_rank.runner_fatigue_guard.contracts import (
    DebiasedScoreResult,
    FatigueConfig,
    FatigueFusionInput,
)
from marathon_race_rank.runner_fatigue_guard.fatigue_penalizer import (
    compute_exposure_fatigue,
    ips_debias_utility,
    robust_zscore,
)


class RunnerFatigueService:
    """Fuses utility, cutoff urgency, and exposure fatigue via z-score & IPS debiasing."""

    def __init__(
        self,
        store: RaceSQLiteStore | None = None,
        config: FatigueConfig | None = None,
    ) -> None:
        self.store = store
        self.config = config or FatigueConfig()
        self.sync_policy_from_store()

    def sync_policy_from_store(self) -> None:
        """Read latest fusion weights and fatigue decay parameters if a store is attached."""
        if self.store is None:
            return
        active = self.store.get_active_policy()
        if active is None:
            return
        payload = active.get("payload", {})
        fw = payload.get("fusion_weights", {})
        self.config = FatigueConfig(
            decay_rate=float(payload.get("fatigue_decay_rate", self.config.decay_rate)),
            min_propensity=float(payload.get("min_propensity", self.config.min_propensity)),
            position_power=self.config.position_power,
            zscore_eps=self.config.zscore_eps,
            w_utility=float(fw.get("utility", self.config.w_utility)),
            w_urgency=float(fw.get("urgency", self.config.w_urgency)),
            w_fatigue=float(fw.get("fatigue", self.config.w_fatigue)),
        )

    def fuse_and_penalize(
        self,
        inputs: Sequence[FatigueFusionInput],
    ) -> list[DebiasedScoreResult]:
        """Normalize heterogeneous channels, apply IPS debiasing, and rank fused scores."""
        if not inputs:
            return []
        self.sync_policy_from_store()

        debiased_utilities: list[float] = []
        ips_weights: list[float] = []
        raw_urgencies: list[float] = []
        raw_fatigues: list[float] = []

        for item in inputs:
            deb_util, ips_w = ips_debias_utility(
                raw_utility=item.utility_score,
                historical_slot=item.historical_slot,
                propensity_override=item.propensity_override,
                position_power=self.config.position_power,
                min_propensity=self.config.min_propensity,
            )
            fatigue_val = compute_exposure_fatigue(
                prior_exposures=item.prior_exposures,
                dismissed_count=item.dismissed_count,
                decay_rate=self.config.decay_rate,
            )
            debiased_utilities.append(deb_util)
            ips_weights.append(ips_w)
            raw_urgencies.append(float(item.urgency_score))
            raw_fatigues.append(fatigue_val)

        z_utils = robust_zscore(debiased_utilities, eps=self.config.zscore_eps)
        z_urgs = robust_zscore(raw_urgencies, eps=self.config.zscore_eps)
        z_fats = robust_zscore(raw_fatigues, eps=self.config.zscore_eps)

        results: list[DebiasedScoreResult] = []
        for idx, item in enumerate(inputs):
            fused = (
                self.config.w_utility * z_utils[idx]
                + self.config.w_urgency * z_urgs[idx]
                + self.config.w_fatigue * z_fats[idx]
            )
            results.append(
                DebiasedScoreResult(
                    race_id=item.race_id,
                    z_utility=z_utils[idx],
                    z_urgency=z_urgs[idx],
                    z_fatigue=z_fats[idx],
                    ips_weight=ips_weights[idx],
                    fatigue_penalty=raw_fatigues[idx],
                    fused_score=fused,
                )
            )
        return results
