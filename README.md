> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Marathon Race Rank (`marathon_race_rank`)

Python 3.11 standard-library engine for road-running race recommendation fine ranking, lottery-cutoff urgency boosting, and sliding-window distance-tier diversification.

## Architecture

Seven physically isolated domain subpackages under `src/marathon_race_rank/`:

1. `pace_utility_scorer`: Riegel PB qualification projection, stabilized Softmax/LogSumExp (``), temperature calibration minimizing ECE, and energy-based OOD rejection for non-running events (``).
2. `lottery_cutoff_decay`: Strict half-open `[reg_open, reg_close)` UTC interval validation (``) and exponential cutoff urgency decay with policy-version cache invalidation (``).
3. `distance_tier_spread`: Sliding-window category caps across `Full 42k`, `Half 21k`, `Trail 50k` and `10k` combined with Maximal Marginal Relevance (MMR) reranking.
4. `organizer_cap_window`: Deterministic `(priority, rule_id)` conflict resolution (``) and Hamilton largest-remainder quota allocation conserving exact slot sums (``).
5. `runner_fatigue_guard`: Welford Z-score heterogeneous channel calibration, clipped IPS position debiasing (``), and exponential exposure-fatigue decay.
6. `race_rank_versioner`: Stage DAG cycle detection (``), SQLite WAL policy edition commits, optimistic-concurrency (OCC) publish with automatic rebase, rollback, and cross-module cache invalidation propagation.
7. `marathon_rerank_log`: Empty-candidate-set and zero-relevant-set safe `NDCG@K` / `MRR` / `ILD` metrics (``) plus SQLite WAL and atomic JSON audit snapshots.
8. `race_leaderboard`: Policy-pinned race leaderboards built from the registration recommendation entry. Every board and score row records its exact `(edition_id, config_hash)`, an immutable `PolicySnapshot` keeps pace/fatigue/cutoff/spread on one edition across a version switch, and emergency rollbacks adjudicate in-flight/published boards (quarantine, last-good fallback, on-demand recompute) without a bulk recompute.

## Quick Start

Run the unit test suite (Python 3.11 stdlib only):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Run CLI demos:

```bash
PYTHONPATH=src python3 -m marathon_race_rank.cli demo
PYTHONPATH=src python3 -m marathon_race_rank.cli degraded
PYTHONPATH=src python3 -m marathon_race_rank.cli publish --edition-id ed-2026-v2 --half-life 24.0
PYTHONPATH=src python3 -m marathon_race_rank.cli board --scope-key runner-sh-305
PYTHONPATH=src python3 -m marathon_race_rank.cli boards --scope-key runner-sh-305
PYTHONPATH=src python3 -m marathon_race_rank.cli request-board --board-id board-xxxxxxxxxxxx
PYTHONPATH=src python3 -m marathon_race_rank.cli rollback --edition-id ed-2026-spring-v1
PYTHONPATH=src python3 -m marathon_race_rank.cli inspect
```

Leaderboard HTTP endpoints:

```bash
# Build a policy-pinned board from the same sample payload as /races/rerank
curl -s -XPOST http://127.0.0.1:8000/api/v1/races/boards/build -d @sample.json
# List boards (filter by scope_key or policy_edition), fetch one, or adjudicate delivery
curl -s "http://127.0.0.1:8000/api/v1/races/boards?policy_edition=ed-2026-spring-v1"
curl -s http://127.0.0.1:8000/api/v1/races/boards/board-xxxxxxxxxxxx
curl -s -XPOST http://127.0.0.1:8000/api/v1/races/boards/request -d '{"board_id":"board-xxxxxxxxxxxx"}'
```

Start the HTTP API server (port `18610` via Docker Compose, `8000` inside container):

```bash
docker compose up --build -d
curl -s http://127.0.0.1:18610/healthz
curl -s http://127.0.0.1:18610/routes
```
