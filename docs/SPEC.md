# Technical Specification (`marathon_race_rank`)

## 1. Domain Contracts & Data Structures

- **RunnerProfile** (`pace_utility_scorer/contracts.py`):
  - `target_distance_km: float`, `weekly_mileage_km: float`, `pb_marathon_min: float`, `pb_half_min: float`, `elevation_tolerance_m: float`, `preferred_tiers: tuple[str, ...]`, `calibration_temperature: float > 0`.
- **RaceCandidate** (`pace_utility_scorer/contracts.py`):
  - `sport_type` must belong to `{"road_running", "marathon", "half_marathon", "10k_road", "trail_running"}`.
  - `distance_tier` belongs to `{"Full 42k", "Half 21k", "10k", "Trail 50k"}`.
  - `reg_open_utc`, `reg_close_utc`: ISO-8601 timestamps normalized to UTC epoch seconds (`Z` or explicit offset).
- **Rerank Output & Audit Receipt** (`marathon_rerank_log/contracts.py`):
  - `RankingMetrics` always carries `status_code` in `{"OK", "EMPTY_CANDIDATES", "ZERO_RELEVANT_RACES", "SINGLETON_LIST"}` and explicit `empty_query_count` / `zero_rel_count`.

## 2. Core Mathematical & Algorithmic Definitions

1. **Riegel PB Projection & Qualification Probability**:
   - $T_{\text{proj}} = T_{\text{base}} \cdot (D_{\text{race}} / D_{\text{base}})^{1.06} + 0.012 \cdot \max(0, \text{elev\_gain} - 150)$
   - $P(\text{qual}) = \sigma((T_{\text{qual}} - T_{\text{proj}}) / 12.0)$ using overflow-safe sigmoid.
2. **Stabilized Softmax & Temperature Calibration**:
   - $z_i = \text{logit}_i / T$, $m = \max_j z_j$, $p_i = \frac{\exp(z_i - m)}{\sum_j \exp(z_j - m)}$, $\text{LogSumExp} = m + \ln \sum_j \exp(z_j - m)$.
   - Tolerance against 60-digit `Decimal` oracle: `atol < 1e-6` even on logits reaching `±500`.
   - Helmholtz free energy $E(x) = -T \cdot \text{LogSumExp}(z)$; non-running or out-of-manifold events trigger `ood_rejected = True`.
3. **Half-Open Registration Window & Exponential Cutoff Decay**:
   - Active iff $t_{\text{open}} \le t_{\text{now}} < t_{\text{close}}$.
   - Remaining hours $h = (t_{\text{close}} - t_{\text{now}}) / 3600$.
   - Urgency boost $u(h) = \min(\text{cap}, B_{\max} \cdot \exp(-\ln 2 \cdot h / h_{1/2}) \cdot m_{\text{surge}}(h))$.
4. **Hamilton Largest-Remainder Quota Conservation**:
   - Allocates $\lfloor s_k \rfloor$ then distributes remaining slots by descending fractional remainder $s_k - \lfloor s_k \rfloor$ respecting caps $c_k$, asserting $\sum_k a_k = \min(N, \sum_k c_k)$.
5. **Welford Z-Score Fusion & IPS Position Debiasing**:
   - $p_{\text{pos}} = \max(p_{\min}, \text{slot}^{-\alpha})$, $w_{\text{ips}} = 1 / p_{\text{pos}}$.
   - Debiased utility $u' = u \cdot (1 + 0.35 \ln(w_{\text{ips}}))$.
   - Each channel is Welford Z-score normalized before linear combination $S = w_u Z(u') + w_c Z(c) + w_f Z(f)$, guaranteeing invariance to positive constant scaling of any raw channel.
6. **Sliding-Window MMR Diversification**:
   - Iteratively selects $i^* = \arg\max_{i \in \text{eligible}} [\lambda S_i - (1 - \lambda) \max_{j \in R} \text{sim}(i, j) - \gamma \cdot \text{freq}_{\text{win}}(\text{tier}_i)]$, enforcing `max_per_tier_in_window` over the trailing `window_size - 1` slots.
7. **Empty-Safe Ranking Metrics**:
   - $\text{NDCG}@K = \text{DCG}@K / \text{IDCG}@K$ when $\text{IDCG}@K > 0$; returns `(0.0, ZERO_RELEVANT_RACES)` or `(0.0, EMPTY_CANDIDATES)` otherwise.
   - $\text{ILD}$ computes mean pairwise cosine distance for $n \ge 2$ and returns `(0.0, SINGLETON_LIST)` or `(0.0, EMPTY_CANDIDATES)` for $n < 2$.

## 3. Policy Versioning, Pinned Leaderboards & Cache Invalidation Propagation

- `race_rank_versioner` validates the 6-stage pipeline DAG for acyclicity (`validate_stage_dag`), computes a 16-hex SHA-256 `config_hash` over canonical sorted JSON, commits `(edition_id, config_hash)` to SQLite WAL (`policy_versions`), and synchronously invalidates caches in `lottery_cutoff_decay`, `distance_tier_spread`, and `organizer_cap_window` while recording an immutable transition event in `marathon_rerank_log`.
- Any downstream service invoked independently also compares its local `_active_stamp` against `store.get_active_policy()` and flushes stale cached entries automatically.
- **Optimistic-concurrency publish (OCC)**: `save_policy_edition_if_active` commits inside one `BEGIN IMMEDIATE` transaction and succeeds only when the active edition still equals the caller's declared base. A concurrent winner moves the active edition first, so the loser raises `PolicyConflictError`, rebases its own `policy_updates` onto the winner's now-active payload, and retries (`max_rebase_attempts`, default 8). Both publishes therefore report success and the last-effective edition's payload contains every change either caller accepted; the losing receipt is flagged `conflict_rebased` and names the concurrent edition.
- **Policy-pinned leaderboards** (`race_leaderboard`): `build_race_board` captures one immutable `PolicySnapshot(edition_id, config_hash, payload)` before any scoring. Pace calibration, cutoff urgency, fatigue fusion, tier spread, and quota allocation all accept `pinned_snapshot` and read parameters exclusively from it (bypassing mutable shared caches), so a publish/rollback landing mid-computation cannot mix editions. The pipeline hard-checks that every stage stamp equals `snapshot.stamp_label()` and `assert_board_pins_single_edition` verifies every `BoardScoreRecord` carries the identical `(edition_id, config_hash)`; the board and each row persist that stamp for full traceability.
- **Leaderboard lifecycle & rollback adjudication**: boards are persisted as `IN_FLIGHT -> PUBLISHED`, with `QUARANTINED` / `SUPERSEDED` states. An emergency `rollback_policy` marks the displaced bad edition `is_valid = 0` and `adjudicate_rollback` quarantines every board pinned to an invalidated edition (in-flight builds are allowed to finish but their finalized result is poisoned, never auto-served). Delivery is ruled per request: `SERVE` when the edition is still valid; `FALLBACK_LAST_GOOD` serves the newest still-valid board for the same scope (no recompute on the near-cutoff critical path); otherwise `PENDING_RECOMPUTE`, or `RECOMPUTED` when the cached sample inputs allow an on-demand single-board rebuild. No bulk recompute of all in-flight boards is performed.
- **Same-sample parity**: `compute_sample_fingerprint` hashes the canonical `(runner, candidates, now_utc, top_k)` sample independently of policy edition, so a board recomputed under the restored edition after rollback shares the fingerprint and reproduces the pre-rollback good board's exact ordering and per-row pace/urgency/fatigue/fused scores.
