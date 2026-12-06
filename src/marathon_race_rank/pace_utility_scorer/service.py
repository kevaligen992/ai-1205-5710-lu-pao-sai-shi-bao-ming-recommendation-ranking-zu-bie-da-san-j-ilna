"""Public service facade for pace compatibility scoring, calibration, and OOD gating."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from marathon_race_rank.pace_utility_scorer.contracts import (
    CalibrationReport,
    PaceScoreResult,
    RaceCandidate,
    RunnerProfile,
)
from marathon_race_rank.pace_utility_scorer.utility_model import (
    compute_free_energy,
    decimal_softmax_oracle,
    detect_ood_candidate,
    fit_temperature,
    score_candidate_logit,
    stabilized_softmax,
)

if TYPE_CHECKING:
    from marathon_race_rank.race_leaderboard.contracts import PolicySnapshot


class PaceUtilityService:
    """Scores in-distribution races using calibrated softmax and rejects OOD events."""

    def __init__(self, default_temperature: float = 1.25, ood_energy_threshold: float = -1.2) -> None:
        self.default_temperature = float(default_temperature)
        self.ood_energy_threshold = float(ood_energy_threshold)

    def score_batch(
        self,
        runner: RunnerProfile,
        candidates: Sequence[RaceCandidate],
        temperature: float | None = None,
        raw_logit_overrides: dict[str, float] | None = None,
        pinned_snapshot: "PolicySnapshot | None" = None,
    ) -> list[PaceScoreResult]:
        """Score a batch of race candidates with temperature scaling and OOD filtering.

        A supplied ``pinned_snapshot`` sources the calibration temperature and OOD energy
        threshold from one pinned policy edition so pace scoring cannot drift across editions
        mid-board.
        """
        if not candidates:
            return []
        if pinned_snapshot is not None:
            payload = pinned_snapshot.payload
            ood_threshold = float(payload.get("ood_energy_threshold", self.ood_energy_threshold))
            if temperature is None:
                temperature = float(
                    payload.get("calibration_temperature", runner.calibration_temperature or self.default_temperature)
                )
        else:
            ood_threshold = self.ood_energy_threshold
        temp = float(temperature if temperature is not None else runner.calibration_temperature or self.default_temperature)
        overrides = raw_logit_overrides or {}

        prelim: list[tuple[RaceCandidate, float, float, float, bool, str, float]] = []
        in_dist_indices: list[int] = []
        in_dist_logits: list[float] = []

        for idx, cand in enumerate(candidates):
            ood_flag, ood_reason, ood_energy = detect_ood_candidate(
                cand, runner, energy_threshold=ood_threshold
            )
            if cand.race_id in overrides:
                raw_logit = float(overrides[cand.race_id])
                pb_prob = 0.5
                elev_fit = 0.5
            else:
                raw_logit, pb_prob, elev_fit = score_candidate_logit(runner, cand)

            prelim.append((cand, raw_logit, pb_prob, elev_fit, ood_flag, ood_reason, ood_energy))
            if not ood_flag:
                in_dist_indices.append(idx)
                in_dist_logits.append(raw_logit)

        calibrated_probs = [0.0] * len(candidates)
        batch_energy = compute_free_energy(in_dist_logits, temperature=temp) if in_dist_logits else 0.0
        if in_dist_logits:
            probs, _ = stabilized_softmax(in_dist_logits, temperature=temp)
            for list_pos, orig_idx in enumerate(in_dist_indices):
                calibrated_probs[orig_idx] = probs[list_pos]

        results: list[PaceScoreResult] = []
        for idx, (cand, raw_logit, pb_prob, elev_fit, ood_flag, ood_reason, ood_energy) in enumerate(prelim):
            energy = ood_energy if ood_flag else batch_energy
            results.append(
                PaceScoreResult(
                    race_id=cand.race_id,
                    raw_logit=raw_logit,
                    calibrated_prob=0.0 if ood_flag else calibrated_probs[idx],
                    pb_qual_prob=0.0 if ood_flag else pb_prob,
                    elevation_fit=0.0 if ood_flag else elev_fit,
                    ood_rejected=ood_flag,
                    ood_reason=ood_reason,
                    energy_score=energy,
                )
            )
        return results

    def calibrate_temperature(
        self,
        logits_groups: Sequence[Sequence[float]],
        positive_indices: Sequence[int],
        ood_count: int = 0,
    ) -> CalibrationReport:
        """Fit optimal calibration temperature and return ECE comparison report."""
        best_temp, ece_before, ece_after = fit_temperature(logits_groups, positive_indices)
        sample_count = sum(len(group) for group in logits_groups)
        return CalibrationReport(
            ece_before=ece_before,
            ece_after=ece_after,
            temperature=best_temp,
            sample_count=sample_count,
            ood_count=ood_count,
        )

    @staticmethod
    def softmax_with_oracle_parity(logits: Sequence[float], temperature: float = 1.0) -> tuple[list[float], float]:
        """Compute stabilized softmax and verify max absolute error against Decimal oracle."""
        probs, lse = stabilized_softmax(logits, temperature=temperature)
        oracle = decimal_softmax_oracle(logits, temperature=temperature)
        max_err = max((abs(a - b) for a, b in zip(probs, oracle)), default=0.0)
        return probs, max_err
