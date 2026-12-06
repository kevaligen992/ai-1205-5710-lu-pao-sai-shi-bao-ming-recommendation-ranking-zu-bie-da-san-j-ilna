"""SQLite WAL state store, atomic JSON snapshots, and read-only container fallback."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence


DEFAULT_POLICY: dict[str, Any] = {
    "edition_id": "ed-2026-spring-v1",
    "calibration_temperature": 1.25,
    "ood_energy_threshold": -1.2,
    "cutoff_half_life_hours": 48.0,
    "cutoff_max_boost": 2.5,
    "cutoff_surge_threshold_hours": 24.0,
    "cutoff_surge_multiplier": 1.35,
    "sliding_window_size": 4,
    "max_per_tier_in_window": 2,
    "mmr_lambda": 0.68,
    "tier_weights": {
        "Full 42k": 0.35,
        "Half 21k": 0.35,
        "10k": 0.15,
        "Trail 50k": 0.15,
    },
    "tier_caps": {
        "Full 42k": 6,
        "Half 21k": 6,
        "10k": 4,
        "Trail 50k": 4,
    },
    "fatigue_decay_rate": 0.35,
    "min_propensity": 0.08,
    "fusion_weights": {
        "utility": 0.55,
        "urgency": 0.30,
        "fatigue": -0.15,
    },
    "organizer_rules": [],
}


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string with Z suffix."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_config_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest of a canonical JSON policy object."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _is_dir_writable(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / f".write_probe_{os.getpid()}_{uuid.uuid4().hex[:6]}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def resolve_writable_dir(preferred: str | Path | None = None) -> Path:
    """Resolve a writable directory, falling back to temp storage if preferred is read-only."""
    if preferred is not None:
        candidate = Path(preferred)
        if _is_dir_writable(candidate):
            return candidate
    fallback = Path(tempfile.gettempdir()) / "marathon_race_rank"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def resolve_writable_path(requested_path: str | Path | None = None, default_name: str = "state.sqlite3") -> Path:
    """Resolve a writable file path with automatic fallback for read-only /work mounts."""
    if requested_path is None:
        env_path = os.environ.get("MARATHON_DB_PATH")
        requested_path = env_path if env_path else Path(tempfile.gettempdir()) / "marathon_race_rank" / default_name
    target = Path(requested_path)
    if _is_dir_writable(target.parent):
        return target
    fallback_dir = resolve_writable_dir(None)
    return fallback_dir / target.name


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    """Atomically write JSON via temp file + fsync + os.replace with read-only fallback."""
    target = Path(path)
    parent = resolve_writable_dir(target.parent)
    final_path = parent / target.name
    encoded = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, final_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return final_path


def load_policy_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load policy configuration from JSON file or return built-in defaults."""
    merged = json.loads(json.dumps(DEFAULT_POLICY))
    candidate = Path(path) if path is not None else None
    if candidate is None:
        env_cfg = os.environ.get("MARATHON_CONFIG_PATH")
        if env_cfg:
            candidate = Path(env_cfg)
        else:
            repo_cfg = Path(__file__).resolve().parents[3] / "configs" / "policy.json"
            if repo_cfg.is_file():
                candidate = repo_cfg
    if candidate is not None and candidate.is_file():
        loaded = json.loads(candidate.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            merged.update(loaded)
    return merged


class PolicyConflictError(RuntimeError):
    """Raised when an optimistic-concurrency publish detects a concurrent policy commit."""

    def __init__(self, expected_edition_id: str, actual_edition_id: str) -> None:
        self.expected_edition_id = expected_edition_id
        self.actual_edition_id = actual_edition_id
        super().__init__(
            f"Policy moved from base edition '{expected_edition_id}' to '{actual_edition_id}'; "
            "caller must rebase its updates onto the new active edition."
        )


class RaceSQLiteStore:
    """SQLite WAL persistence for policy editions, cache epochs, and rerank audit logs."""

    def __init__(self, db_path: str | Path | None = None, initial_policy: dict[str, Any] | None = None) -> None:
        self.db_path = resolve_writable_path(db_path, default_name="marathon_state.sqlite3")
        self._init_schema()
        if initial_policy is not None:
            self.ensure_initial_policy(initial_policy)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
            except sqlite3.DatabaseError:
                pass
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS policy_versions (
                    edition_id TEXT PRIMARY KEY,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    is_valid INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cache_epochs (
                    module_name TEXT PRIMARY KEY,
                    edition_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rerank_runs (
                    entry_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    runner_id TEXT NOT NULL,
                    edition_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    status_code TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS version_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    edition_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS race_boards (
                    board_id TEXT PRIMARY KEY,
                    scope_key TEXT NOT NULL,
                    status TEXT NOT NULL,
                    policy_edition TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    edition_valid INTEGER NOT NULL DEFAULT 1,
                    delivery_verdict TEXT NOT NULL DEFAULT 'SERVE',
                    sample_fingerprint TEXT NOT NULL,
                    replaced_by_board_id TEXT,
                    adjudication_reason TEXT,
                    created_at TEXT NOT NULL,
                    finalized_at TEXT
                );
                CREATE TABLE IF NOT EXISTS race_board_rows (
                    board_id TEXT NOT NULL,
                    rank_position INTEGER NOT NULL,
                    race_id TEXT NOT NULL,
                    distance_tier TEXT NOT NULL,
                    pace_score REAL NOT NULL,
                    urgency_score REAL NOT NULL,
                    fatigue_score REAL NOT NULL,
                    fused_score REAL NOT NULL,
                    policy_edition TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    PRIMARY KEY (board_id, rank_position)
                );
                CREATE INDEX IF NOT EXISTS idx_race_boards_scope ON race_boards(scope_key, created_at);
                CREATE INDEX IF NOT EXISTS idx_race_boards_edition ON race_boards(policy_edition);
                """
            )
            # Migrate databases created before edition-validity / board adjudication existed.
            existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(policy_versions);").fetchall()}
            if "is_valid" not in existing_cols:
                conn.execute("ALTER TABLE policy_versions ADD COLUMN is_valid INTEGER NOT NULL DEFAULT 1;")
            board_cols = {row["name"] for row in conn.execute("PRAGMA table_info(race_boards);").fetchall()}
            if board_cols and "adjudication_reason" not in board_cols:
                conn.execute("ALTER TABLE race_boards ADD COLUMN adjudication_reason TEXT;")
            if board_cols and "replaced_by_board_id" not in board_cols:
                conn.execute("ALTER TABLE race_boards ADD COLUMN replaced_by_board_id TEXT;")

    def ensure_initial_policy(self, policy: dict[str, Any]) -> tuple[str, str]:
        """Seed the active policy edition if no edition is active yet."""
        existing = self.get_active_policy()
        if existing is not None:
            return existing["edition_id"], existing["config_hash"]
        edition_id = str(policy.get("edition_id") or "ed-2026-spring-v1")
        return self.save_policy_edition(edition_id, policy, activate=True)

    def save_policy_edition(
        self,
        edition_id: str,
        payload: dict[str, Any],
        activate: bool = True,
    ) -> tuple[str, str]:
        """Persist a policy edition and optionally mark it active in a single transaction."""
        normalized = dict(payload)
        normalized["edition_id"] = edition_id
        config_hash = compute_config_hash(normalized)
        encoded = json.dumps(normalized, sort_keys=True, ensure_ascii=False)
        now_ts = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                if activate:
                    conn.execute("UPDATE policy_versions SET is_active = 0 WHERE is_active = 1;")
                conn.execute(
                    """
                    INSERT INTO policy_versions(edition_id, config_hash, payload_json, is_active, is_valid, created_at)
                    VALUES (?, ?, ?, ?, 1, ?)
                    ON CONFLICT(edition_id) DO UPDATE SET
                        config_hash = excluded.config_hash,
                        payload_json = excluded.payload_json,
                        is_active = excluded.is_active,
                        is_valid = excluded.is_valid,
                        created_at = excluded.created_at
                    """,
                    (edition_id, config_hash, encoded, 1 if activate else 0, now_ts),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        return edition_id, config_hash

    def save_policy_edition_if_active(
        self,
        edition_id: str,
        payload: dict[str, Any],
        expected_active_edition: str,
    ) -> tuple[str, str, str]:
        """Optimistic-concurrency commit: succeed only when the active edition still matches the base.

        Two publishes racing against the same base edition serialize inside one BEGIN IMMEDIATE
        transaction. The loser sees that the active edition moved and raises PolicyConflictError
        instead of silently overwriting the winner's accepted changes, so the caller can rebase.
        Returns ``(edition_id, config_hash, previous_edition_id)`` on success.
        """
        normalized = dict(payload)
        normalized["edition_id"] = edition_id
        config_hash = compute_config_hash(normalized)
        encoded = json.dumps(normalized, sort_keys=True, ensure_ascii=False)
        now_ts = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                row = conn.execute(
                    "SELECT edition_id FROM policy_versions WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                current_active = str(row["edition_id"]) if row is not None else None
                if current_active != expected_active_edition:
                    conn.execute("ROLLBACK;")
                    raise PolicyConflictError(expected_active_edition, str(current_active))
                conn.execute("UPDATE policy_versions SET is_active = 0 WHERE is_active = 1;")
                conn.execute(
                    """
                    INSERT INTO policy_versions(edition_id, config_hash, payload_json, is_active, is_valid, created_at)
                    VALUES (?, ?, ?, 1, 1, ?)
                    ON CONFLICT(edition_id) DO UPDATE SET
                        config_hash = excluded.config_hash,
                        payload_json = excluded.payload_json,
                        is_active = 1,
                        is_valid = 1,
                        created_at = excluded.created_at
                    """,
                    (edition_id, config_hash, encoded, now_ts),
                )
                conn.execute("COMMIT;")
            except PolicyConflictError:
                raise
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        return edition_id, config_hash, str(expected_active_edition)

    def set_edition_validity(self, edition_id: str, is_valid: bool) -> None:
        """Mark a policy edition valid/invalid. Invalidated editions poison every board pinned to them."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE policy_versions SET is_valid = ? WHERE edition_id = ?;",
                (1 if is_valid else 0, edition_id),
            )

    def is_edition_valid(self, edition_id: str) -> bool:
        """Return whether a stored policy edition is still valid (not invalidated by a rollback)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT is_valid FROM policy_versions WHERE edition_id = ?;",
                (edition_id,),
            ).fetchone()
        return bool(row["is_valid"]) if row is not None else False

    def list_board_editions(self) -> list[str]:
        """Distinct policy editions currently pinned by at least one leaderboard build."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT policy_edition FROM race_boards ORDER BY policy_edition;"
            ).fetchall()
        return [str(r["policy_edition"]) for r in rows]

    def activate_policy_edition(self, edition_id: str) -> dict[str, Any]:
        """Switch active policy to an already-stored edition."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                row = conn.execute(
                    "SELECT edition_id, config_hash, payload_json, created_at FROM policy_versions WHERE edition_id = ?",
                    (edition_id,),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK;")
                    raise KeyError(f"Unknown policy edition_id: {edition_id}")
                conn.execute("UPDATE policy_versions SET is_active = 0 WHERE is_active = 1;")
                conn.execute("UPDATE policy_versions SET is_active = 1, is_valid = 1 WHERE edition_id = ?", (edition_id,))
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.DatabaseError:
                    pass
                raise
        return {
            "edition_id": row["edition_id"],
            "config_hash": row["config_hash"],
            "payload": json.loads(row["payload_json"]),
            "created_at": row["created_at"],
        }

    def get_active_policy(self) -> dict[str, Any] | None:
        """Return currently active policy edition metadata and payload, or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT edition_id, config_hash, payload_json, created_at FROM policy_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return {
            "edition_id": row["edition_id"],
            "config_hash": row["config_hash"],
            "payload": json.loads(row["payload_json"]),
            "created_at": row["created_at"],
        }

    def list_policy_editions(self) -> list[dict[str, Any]]:
        """List stored policy editions in reverse creation order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT edition_id, config_hash, is_active, created_at FROM policy_versions ORDER BY rowid DESC"
            ).fetchall()
        return [
            {
                "edition_id": r["edition_id"],
                "config_hash": r["config_hash"],
                "is_active": bool(r["is_active"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def record_cache_epoch(self, module_name: str, edition_id: str, config_hash: str) -> None:
        """Record the latest invalidated/active policy stamp observed by a module."""
        now_ts = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cache_epochs(module_name, edition_id, config_hash, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(module_name) DO UPDATE SET
                    edition_id = excluded.edition_id,
                    config_hash = excluded.config_hash,
                    updated_at = excluded.updated_at
                """,
                (module_name, edition_id, config_hash, now_ts),
            )

    def get_cache_epoch(self, module_name: str) -> tuple[str, str] | None:
        """Return (edition_id, config_hash) last recorded for a module."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT edition_id, config_hash FROM cache_epochs WHERE module_name = ?",
                (module_name,),
            ).fetchone()
        if row is None:
            return None
        return str(row["edition_id"]), str(row["config_hash"])

    def append_rerank_run(
        self,
        entry_id: str,
        run_id: str,
        runner_id: str,
        edition_id: str,
        config_hash: str,
        status_code: str,
        summary: dict[str, Any],
    ) -> None:
        """Persist a rerank run audit record."""
        now_ts = utc_now_iso()
        encoded = json.dumps(summary, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO rerank_runs(entry_id, run_id, runner_id, edition_id, config_hash, status_code, summary_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (entry_id, run_id, runner_id, edition_id, config_hash, status_code, encoded, now_ts),
            )

    def list_rerank_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Fetch recent rerank audit records."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT entry_id, run_id, runner_id, edition_id, config_hash, status_code, summary_json, created_at
                FROM rerank_runs ORDER BY rowid DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            {
                "entry_id": r["entry_id"],
                "run_id": r["run_id"],
                "runner_id": r["runner_id"],
                "edition_id": r["edition_id"],
                "config_hash": r["config_hash"],
                "status_code": r["status_code"],
                "summary": json.loads(r["summary_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def append_version_event(
        self,
        event_id: str,
        event_type: str,
        edition_id: str,
        config_hash: str,
        detail: dict[str, Any],
    ) -> None:
        """Persist a policy version change or cache invalidation event."""
        now_ts = utc_now_iso()
        encoded = json.dumps(detail, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO version_events(event_id, event_type, edition_id, config_hash, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (event_id, event_type, edition_id, config_hash, encoded, now_ts),
            )

    def list_version_events(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent version propagation events."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT event_id, event_type, edition_id, config_hash, detail_json, created_at
                FROM version_events ORDER BY rowid DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            {
                "event_id": r["event_id"],
                "event_type": r["event_type"],
                "edition_id": r["edition_id"],
                "config_hash": r["config_hash"],
                "detail": json.loads(r["detail_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Race leaderboard builds (policy-pinned, rollback-adjudicated)
    # ------------------------------------------------------------------

    def insert_race_board(
        self,
        board_id: str,
        scope_key: str,
        status: str,
        policy_edition: str,
        config_hash: str,
        sample_fingerprint: str,
        delivery_verdict: str = "SERVE",
        edition_valid: bool = True,
    ) -> None:
        """Open or insert a leaderboard build row before computation starts."""
        now_ts = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO race_boards(
                    board_id, scope_key, status, policy_edition, config_hash, edition_valid,
                    delivery_verdict, sample_fingerprint, replaced_by_board_id,
                    adjudication_reason, created_at, finalized_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, NULL)
                """,
                (
                    board_id,
                    scope_key,
                    status,
                    policy_edition,
                    config_hash,
                    1 if edition_valid else 0,
                    delivery_verdict,
                    sample_fingerprint,
                    now_ts,
                ),
            )

    def replace_board_rows(self, board_id: str, rows: Sequence[dict[str, Any]]) -> None:
        """Atomically replace the ordered score rows of a board."""
        with self._connect() as conn:
            conn.execute("DELETE FROM race_board_rows WHERE board_id = ?;", (board_id,))
            conn.executemany(
                """
                INSERT INTO race_board_rows(
                    board_id, rank_position, race_id, distance_tier,
                    pace_score, urgency_score, fatigue_score, fused_score,
                    policy_edition, config_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        board_id,
                        int(r["rank_position"]),
                        str(r["race_id"]),
                        str(r["distance_tier"]),
                        float(r["pace_score"]),
                        float(r["urgency_score"]),
                        float(r["fatigue_score"]),
                        float(r["fused_score"]),
                        str(r["policy_edition"]),
                        str(r["config_hash"]),
                    )
                    for r in rows
                ],
            )

    def finalize_race_board(
        self,
        board_id: str,
        status: str,
        delivery_verdict: str,
        edition_valid: bool,
        adjudication_reason: str | None = None,
    ) -> None:
        """Mark a board finalized and record its delivery adjudication outcome."""
        now_ts = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE race_boards
                SET status = ?, delivery_verdict = ?, edition_valid = ?,
                    adjudication_reason = ?, finalized_at = ?
                WHERE board_id = ?;
                """,
                (status, delivery_verdict, 1 if edition_valid else 0, adjudication_reason, now_ts, board_id),
            )

    def update_board_delivery(
        self,
        board_id: str,
        status: str,
        delivery_verdict: str,
        edition_valid: bool,
        adjudication_reason: str | None = None,
        replaced_by_board_id: str | None = None,
    ) -> None:
        """Update lifecycle/delivery fields of an existing board (rollback adjudication or recompute)."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE race_boards
                SET status = ?, delivery_verdict = ?, edition_valid = ?,
                    adjudication_reason = COALESCE(?, adjudication_reason),
                    replaced_by_board_id = COALESCE(?, replaced_by_board_id)
                WHERE board_id = ?;
                """,
                (
                    status,
                    delivery_verdict,
                    1 if edition_valid else 0,
                    adjudication_reason,
                    replaced_by_board_id,
                    board_id,
                ),
            )

    def _board_row_to_dict(self, row: sqlite3.Row, include_rows: bool) -> dict[str, Any]:
        payload = {
            "board_id": row["board_id"],
            "scope_key": row["scope_key"],
            "status": row["status"],
            "policy_edition": row["policy_edition"],
            "config_hash": row["config_hash"],
            "edition_valid": bool(row["edition_valid"]),
            "delivery_verdict": row["delivery_verdict"],
            "created_at": row["created_at"],
            "finalized_at": row["finalized_at"],
            "sample_fingerprint": row["sample_fingerprint"],
            "replaced_by_board_id": row["replaced_by_board_id"],
            "adjudication_reason": row["adjudication_reason"],
        }
        if include_rows:
            with self._connect() as conn:
                rr = conn.execute(
                    """
                    SELECT board_id, rank_position, race_id, distance_tier,
                           pace_score, urgency_score, fatigue_score, fused_score,
                           policy_edition, config_hash
                    FROM race_board_rows WHERE board_id = ? ORDER BY rank_position ASC;
                    """,
                    (row["board_id"],),
                ).fetchall()
            payload["rows"] = [dict(r) for r in rr]
        return payload

    def get_race_board(self, board_id: str, include_rows: bool = True) -> dict[str, Any] | None:
        """Fetch a single leaderboard build (optionally with its ordered rows)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM race_boards WHERE board_id = ?;",
                (board_id,),
            ).fetchone()
        if row is None:
            return None
        return self._board_row_to_dict(row, include_rows)

    def list_race_boards(
        self,
        scope_key: str | None = None,
        policy_edition: str | None = None,
        include_rows: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List leaderboard builds filtered by scope and/or policy edition, newest first."""
        clauses: list[str] = []
        params: list[Any] = []
        if scope_key is not None:
            clauses.append("scope_key = ?")
            params.append(scope_key)
        if policy_edition is not None:
            clauses.append("policy_edition = ?")
            params.append(policy_edition)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM race_boards{where} ORDER BY rowid DESC LIMIT ?;",
                params,
            ).fetchall()
        return [self._board_row_to_dict(r, include_rows) for r in rows]

    def latest_race_board(self, scope_key: str, include_rows: bool = True) -> dict[str, Any] | None:
        """Fetch the most recently created board for a scope regardless of status."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM race_boards WHERE scope_key = ? ORDER BY rowid DESC LIMIT 1;",
                (scope_key,),
            ).fetchone()
        if row is None:
            return None
        return self._board_row_to_dict(row, include_rows)

    def latest_deliverable_board(self, scope_key: str, include_rows: bool = True) -> dict[str, Any] | None:
        """Fetch the newest finalized board for a scope whose pinned edition is still valid."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM race_boards
                WHERE scope_key = ? AND status = 'PUBLISHED' AND edition_valid = 1
                ORDER BY rowid DESC LIMIT 1;
                """,
                (scope_key,),
            ).fetchone()
        if row is None:
            return None
        return self._board_row_to_dict(row, include_rows)

    def list_in_flight_boards(self) -> list[dict[str, Any]]:
        """List boards whose computation was open when an emergency rollback landed."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM race_boards WHERE status = 'IN_FLIGHT' ORDER BY rowid ASC;"
            ).fetchall()
        return [self._board_row_to_dict(r, include_rows=False) for r in rows]

    def list_boards_for_edition(self, policy_edition: str) -> list[dict[str, Any]]:
        """List every board pinned to a given policy edition."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM race_boards WHERE policy_edition = ? ORDER BY rowid ASC;",
                (policy_edition,),
            ).fetchall()
        return [self._board_row_to_dict(r, include_rows=False) for r in rows]
