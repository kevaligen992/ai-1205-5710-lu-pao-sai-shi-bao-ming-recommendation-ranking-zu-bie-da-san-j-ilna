"""Stage DAG cycle detection, canonical policy hashing, and policy WAL helpers."""

from __future__ import annotations

from collections import deque
from typing import Sequence

from marathon_race_rank.race_rank_versioner.contracts import StageDependency


DEFAULT_RANKING_DAG: tuple[StageDependency, ...] = (
    StageDependency("pace_utility_scorer", ()),
    StageDependency("lottery_cutoff_decay", ()),
    StageDependency("organizer_cap_window", ()),
    StageDependency("runner_fatigue_guard", ("pace_utility_scorer", "lottery_cutoff_decay")),
    StageDependency("distance_tier_spread", ("runner_fatigue_guard", "organizer_cap_window")),
    StageDependency("marathon_rerank_log", ("distance_tier_spread",)),
)


def _find_cycle_path(adjacency: dict[str, list[str]]) -> list[str]:
    state: dict[str, int] = {}
    parent: dict[str, str | None] = {}

    def _dfs(node: str) -> list[str]:
        state[node] = 1
        for nxt in adjacency.get(node, ()):
            if state.get(nxt, 0) == 0:
                parent[nxt] = node
                cyc = _dfs(nxt)
                if cyc:
                    return cyc
            elif state.get(nxt) == 1:
                path = [nxt]
                cur: str | None = node
                while cur is not None and cur != nxt:
                    path.append(cur)
                    cur = parent.get(cur)
                path.append(nxt)
                path.reverse()
                return path
        state[node] = 2
        return []

    for node in sorted(adjacency):
        if state.get(node, 0) == 0:
            parent[node] = None
            cyc = _dfs(node)
            if cyc:
                return cyc
    return []


def validate_stage_dag(dependencies: Sequence[StageDependency]) -> list[str]:
    """Validate stage dependencies are acyclic and return deterministic topological order."""
    nodes = sorted({dep.stage_name for dep in dependencies} | {p for dep in dependencies for p in dep.depends_on})
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    indeg: dict[str, int] = {n: 0 for n in nodes}

    for dep in dependencies:
        for upstream in sorted(set(dep.depends_on)):
            adj[upstream].append(dep.stage_name)
            indeg[dep.stage_name] += 1

    queue = deque(sorted(n for n, deg in indeg.items() if deg == 0))
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in sorted(adj[cur]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(nodes):
        cycle = _find_cycle_path(adj)
        cycle_str = " -> ".join(cycle) if cycle else "unknown_cycle"
        raise ValueError(f"Cyclic stage dependency detected: {cycle_str}")
    return order
