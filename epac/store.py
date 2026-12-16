"""Durable profile-scoped SQLite + artifact store for EPAC runs."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .models import RunState, utcnow_iso

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    track TEXT NOT NULL DEFAULT 'code',
    status TEXT NOT NULL,
    phase TEXT NOT NULL,
    source_workdir TEXT NOT NULL DEFAULT '.',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    state_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_updated ON runs(updated_at DESC);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    kind TEXT NOT NULL,
    cycle INTEGER NOT NULL DEFAULT 1,
    round_num INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    path TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL,
    FOREIGN KEY(run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_artifacts_run ON artifacts(run_id, created_at);
"""


def _default_data_dir() -> Path:
    """Resolve profile-scoped plugin data dir dynamically (never cached across profile switches)."""
    try:
        from plugins.plugin_storage import plugin_data_dir

        return plugin_data_dir("epac")
    except Exception:
        base = Path.home() / ".hermes" / "plugin-data" / "epac"
        base.mkdir(parents=True, exist_ok=True)
        return base


def _open_conn(data_dir: Path | None) -> sqlite3.Connection:
    if data_dir is None:
        try:
            from plugins.plugin_storage import plugin_db

            conn = plugin_db("epac", "epac.db")
            conn.executescript(_SCHEMA_SQL)
            return conn
        except Exception:
            data_dir = _default_data_dir()

    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "epac.db"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(_SCHEMA_SQL)
    return conn


class EPACStore:
    """Profile-safe durable store for EPAC runs, artifacts, logs, and drafts."""

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self._explicit_dir = Path(data_dir).resolve() if data_dir is not None else None

    @property
    def data_dir(self) -> Path:
        if self._explicit_dir is not None:
            self._explicit_dir.mkdir(parents=True, exist_ok=True)
            return self._explicit_dir
        return _default_data_dir()

    def run_dir(self, run_id: str) -> Path:
        d = self.data_dir / "runs" / run_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _connect(self) -> sqlite3.Connection:
        return _open_conn(self._explicit_dir)

    def save_run(self, state: RunState) -> RunState:
        state.updated_at = utcnow_iso()
        payload = state.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs(run_id, title, track, status, phase, source_workdir, created_at, updated_at, state_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    title = excluded.title,
                    track = excluded.track,
                    status = excluded.status,
                    phase = excluded.phase,
                    source_workdir = excluded.source_workdir,
                    updated_at = excluded.updated_at,
                    state_json = excluded.state_json
                """,
                (
                    state.run_id,
                    state.title,
                    state.track,
                    state.status.value,
                    state.phase.value,
                    state.source_workdir,
                    state.created_at,
                    state.updated_at,
                    payload,
                ),
            )
            conn.commit()
        # Keep a readable snapshot on disk for easy inspection / debugging
        (self.run_dir(state.run_id) / "state.json").write_text(
            json.dumps(state.model_dump(mode="json"), indent=2), encoding="utf-8"
        )
        return state

    def load_run(self, run_id: str) -> RunState | None:
        if run_id == "latest":
            runs = self.list_runs(limit=1)
            if not runs:
                return None
            run_id = runs[0]["run_id"]
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if not row:
            return None
        return RunState.model_validate_json(row[0])

    def list_runs(
        self,
        *,
        status: str | None = None,
        workdir: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if workdir:
            clauses.append("source_workdir = ?")
            params.append(str(Path(workdir).resolve()))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT run_id, title, track, status, phase, source_workdir, created_at, updated_at "
            f"FROM runs {where} ORDER BY updated_at DESC LIMIT ?"
        )
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        keys = ["run_id", "title", "track", "status", "phase", "source_workdir", "created_at", "updated_at"]
        return [dict(zip(keys, r, strict=True)) for r in rows]

    def save_artifact(
        self,
        run_id: str,
        stage: str,
        kind: str,
        artifact_id: str,
        payload: dict[str, Any],
        *,
        cycle: int = 1,
        round_num: int = 1,
    ) -> Path:
        art_dir = self.run_dir(run_id) / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        fname = f"c{cycle}_r{round_num}_{stage}_{kind}_{artifact_id}.json"
        path = art_dir / fname
        encoded = json.dumps(payload, indent=2)
        path.write_text(encoded, encoding="utf-8")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO artifacts(artifact_id, run_id, stage, kind, cycle, round_num, created_at, path, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (artifact_id, run_id, stage, kind, cycle, round_num, utcnow_iso(), str(path), encoded),
            )
            conn.commit()
        return path
