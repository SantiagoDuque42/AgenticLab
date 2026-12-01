"""The results store: one SQLite file with a row per eval and a row per run.

Why SQLite and not a folder of JSON files: the questions you ask of eval results are
queries ("pass rate per task for the last 5 evals on Haiku", "mean cost of
cmapss-rul-target since commit X"). SQLite answers them with no server, ships with
Python, and the file can be opened by any SQL tool (`sqlite3 runs/results.db`).
The JSONL transcripts stay the detailed record; this table is the index over them.

Two tables:

    evals   one row per `miniagent eval` invocation: when, which commit, which config
    runs    one row per (task, repeat) inside an eval: pass/fail, why, cost, steps...

Writes happen from the main thread only (the runner collects results from its
worker threads), so one connection is enough.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

SCHEMA = """
CREATE TABLE IF NOT EXISTS evals (
    id           TEXT PRIMARY KEY,   -- e.g. 20261201T0930Z-haiku-baseline
    created_at   TEXT NOT NULL,      -- ISO 8601, UTC
    finished_at  TEXT,
    label        TEXT NOT NULL,      -- your name for the config, e.g. "notes-on"
    git_commit   TEXT NOT NULL,      -- AgenticLab commit the harness ran from
    git_dirty    INTEGER NOT NULL,   -- 1 if agent code had uncommitted changes
    config_hash  TEXT NOT NULL,      -- same hash = same agent behaviour settings
    config       TEXT NOT NULL,      -- the full EvalConfig as JSON
    model        TEXT NOT NULL,
    repeats      INTEGER NOT NULL,
    task_ids     TEXT NOT NULL,      -- JSON list
    dry_run      INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS runs (
    eval_id      TEXT NOT NULL REFERENCES evals(id),
    task_id      TEXT NOT NULL,
    repeat       INTEGER NOT NULL,
    passed       INTEGER NOT NULL,
    failure      TEXT NOT NULL,      -- "passed" or why not: tests_red, step_limit, ...
    stop_reason  TEXT NOT NULL,
    steps        INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    cache_read_tokens  INTEGER NOT NULL,
    cache_write_tokens INTEGER NOT NULL,
    output_tokens      INTEGER NOT NULL,
    cost_usd     REAL,
    wall_time_s  REAL NOT NULL,
    denied_calls INTEGER NOT NULL,
    metrics      TEXT NOT NULL,      -- JSON object, e.g. {"test_rmse": 18.6}
    summary      TEXT NOT NULL,
    transcript   TEXT,
    PRIMARY KEY (eval_id, task_id, repeat)
);
"""


class RunRow(BaseModel):
    """One graded run. Also the unit a baseline file stores."""

    task_id: str
    repeat: int = 0
    passed: bool
    failure: str
    stop_reason: str = ""
    steps: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    wall_time_s: float = 0.0
    denied_calls: int = 0
    metrics: dict[str, float] = Field(default_factory=dict)
    summary: str = ""
    transcript: str | None = None


class EvalRow(BaseModel):
    id: str
    created_at: str
    finished_at: str | None = None
    label: str
    git_commit: str
    git_dirty: bool
    config_hash: str
    config: dict[str, Any]
    model: str
    repeats: int
    task_ids: list[str]
    dry_run: bool = False


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # writes ---------------------------------------------------------------

    def add_eval(self, ev: EvalRow) -> None:
        row = ev.model_dump()
        row["config"] = json.dumps(row["config"], sort_keys=True)
        row["task_ids"] = json.dumps(row["task_ids"])
        cols = ", ".join(row)
        marks = ", ".join(f":{c}" for c in row)
        with self.db:
            self.db.execute(f"INSERT INTO evals ({cols}) VALUES ({marks})", row)

    def finish_eval(self, eval_id: str, finished_at: str) -> None:
        with self.db:
            self.db.execute("UPDATE evals SET finished_at = ? WHERE id = ?", (finished_at, eval_id))

    def add_run(self, eval_id: str, run: RunRow) -> None:
        row = run.model_dump()
        row["metrics"] = json.dumps(row["metrics"])
        row["eval_id"] = eval_id
        cols = ", ".join(row)
        marks = ", ".join(f":{c}" for c in row)
        with self.db:
            self.db.execute(f"INSERT OR REPLACE INTO runs ({cols}) VALUES ({marks})", row)

    # reads ----------------------------------------------------------------

    def evals(self, include_dry_runs: bool = False, limit: int | None = None) -> list[EvalRow]:
        """Newest first."""
        sql = "SELECT * FROM evals"
        if not include_dry_runs:
            sql += " WHERE dry_run = 0"
        sql += " ORDER BY created_at DESC, id DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [_eval(r) for r in self.db.execute(sql)]

    def get_eval(self, ref: str) -> EvalRow:
        """By id, by unique id prefix, or 'latest' / 'previous' (dry runs included)."""
        if ref in ("latest", "previous"):
            rows = self.evals(include_dry_runs=True, limit=2)
            index = 0 if ref == "latest" else 1
            if len(rows) <= index:
                raise KeyError(f"no {ref} eval in {self.path}")
            return rows[index]
        rows = self.db.execute(
            "SELECT * FROM evals WHERE id = ? OR id LIKE ? ORDER BY id", (ref, f"{ref}%")
        ).fetchall()
        exact = [r for r in rows if r["id"] == ref]
        if exact:
            return _eval(exact[0])
        if len(rows) == 1:
            return _eval(rows[0])
        if not rows:
            raise KeyError(f"no eval matches {ref!r}")
        raise KeyError(f"{ref!r} matches {len(rows)} evals; give more of the id")

    def runs(self, eval_id: str) -> list[RunRow]:
        rows = self.db.execute(
            "SELECT * FROM runs WHERE eval_id = ? ORDER BY task_id, repeat", (eval_id,)
        )
        return [_run(r) for r in rows]

    def mean_cost_by_task(self, model: str) -> dict[str, float]:
        """Past mean cost per task on this model, from real (non-dry) evals. Used to
        estimate what an eval will cost before it starts."""
        rows = self.db.execute(
            """SELECT r.task_id, AVG(r.cost_usd) AS cost FROM runs r
               JOIN evals e ON e.id = r.eval_id
               WHERE e.model = ? AND e.dry_run = 0 AND r.cost_usd IS NOT NULL
               GROUP BY r.task_id""",
            (model,),
        )
        return {r["task_id"]: r["cost"] for r in rows}


def _eval(r: sqlite3.Row) -> EvalRow:
    d = dict(r)
    d["config"] = json.loads(d["config"])
    d["task_ids"] = json.loads(d["task_ids"])
    return EvalRow.model_validate(d)


def _run(r: sqlite3.Row) -> RunRow:
    d = dict(r)
    d.pop("eval_id")
    d["metrics"] = json.loads(d["metrics"])
    return RunRow.model_validate(d)
