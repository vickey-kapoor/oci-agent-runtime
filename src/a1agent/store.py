"""SQLite task queue and transcript store."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from a1agent.util import utcnow

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    prompt TEXT NOT NULL,
    status TEXT NOT NULL,
    workspace TEXT NOT NULL,
    model TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    result TEXT,
    error TEXT,
    max_steps INTEGER NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    cancel_requested INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    kind TEXT NOT NULL,
    name TEXT,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (task_id) REFERENCES tasks(id)
);

CREATE INDEX IF NOT EXISTS idx_tasks_status_created ON tasks(status, created_at);
CREATE INDEX IF NOT EXISTS idx_steps_task ON steps(task_id, step_index);
"""

_STATUSES = ("queued", "running", "succeeded", "failed", "cancelled")


class AmbiguousTaskId(Exception):
    """A short id prefix matched more than one task."""


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    status: str
    workspace: str
    model: str | None
    created_at: str
    started_at: str | None
    finished_at: str | None
    result: str | None
    error: str | None
    max_steps: int
    attempts: int
    cancel_requested: bool


@dataclass(frozen=True)
class Step:
    id: int
    task_id: str
    step_index: int
    kind: str
    name: str | None
    content: str
    created_at: str


def _task(row: sqlite3.Row) -> Task:
    return Task(
        id=row["id"],
        prompt=row["prompt"],
        status=row["status"],
        workspace=row["workspace"],
        model=row["model"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        result=row["result"],
        error=row["error"],
        max_steps=row["max_steps"],
        attempts=row["attempts"],
        cancel_requested=bool(row["cancel_requested"]),
    )


def _step(row: sqlite3.Row) -> Step:
    return Step(
        id=row["id"],
        task_id=row["task_id"],
        step_index=row["step_index"],
        kind=row["kind"],
        name=row["name"],
        content=row["content"],
        created_at=row["created_at"],
    )


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA synchronous=NORMAL")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def init(self) -> None:
        with self._lock:
            self._conn.executescript(_SCHEMA)

    def enqueue(
        self,
        prompt: str,
        workspace: str,
        model: str | None,
        max_steps: int,
        task_id: str | None = None,
    ) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("prompt is empty")
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if len(prompt) > 100_000:
            raise ValueError("prompt is longer than 100000 characters")
        task_id = task_id or uuid.uuid4().hex
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tasks (
                    id, prompt, status, workspace, model, created_at, max_steps, attempts, cancel_requested
                ) VALUES (?, ?, 'queued', ?, ?, ?, ?, 0, 0)
                """,
                (task_id, prompt, workspace, model, utcnow(), max_steps),
            )
        return task_id

    def get(self, task_id: str) -> Task | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return _task(row) if row else None

    def resolve(self, prefix: str) -> Task | None:
        exact = self.get(prefix)
        if exact is not None:
            return exact
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM tasks WHERE id LIKE ? ESCAPE '\\' ORDER BY created_at",
                (escaped + "%",),
            ).fetchall()
        if not rows:
            return None
        if len(rows) > 1:
            raise AmbiguousTaskId(prefix)
        return self.get(rows[0]["id"])

    def claim_next(self) -> Task | None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    """
                    SELECT id FROM tasks
                    WHERE status = 'queued'
                    ORDER BY created_at, id
                    LIMIT 1
                    """
                ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return None
                cur = self._conn.execute(
                    """
                    UPDATE tasks
                    SET status = 'running', started_at = ?, attempts = attempts + 1
                    WHERE id = ? AND status = 'queued'
                    """,
                    (utcnow(), row["id"]),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            if cur.rowcount != 1:
                return None
            return self.get(row["id"])

    def claim(self, task_id: str) -> Task | None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    """
                    UPDATE tasks
                    SET status = 'running', started_at = ?, attempts = attempts + 1
                    WHERE id = ? AND status = 'queued'
                    """,
                    (utcnow(), task_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            if cur.rowcount != 1:
                return None
            return self.get(task_id)

    def succeed(self, task_id: str, result: str) -> None:
        self._finish(task_id, "succeeded", result=result, error=None)

    def fail(self, task_id: str, error: str) -> None:
        self._finish(task_id, "failed", result=None, error=error[:4000])

    def mark_cancelled(self, task_id: str, reason: str) -> None:
        self._finish(task_id, "cancelled", result=None, error=reason[:4000])

    def _finish(self, task_id: str, status: str, result: str | None, error: str | None) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE tasks
                SET status = ?, finished_at = ?, result = ?, error = ?
                WHERE id = ? AND status = 'running'
                """,
                (status, utcnow(), result, error, task_id),
            )

    def request_cancel(self, task_id: str) -> str:
        """Cancel a queued task, or ask a running task to stop between steps.

        Returns 'missing', 'cancelled', 'cancel_requested', or the current status
        when the task is already finished.
        """
        with self._lock:
            row = self._conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                return "missing"
            status = row["status"]
            if status == "queued":
                self._conn.execute(
                    """
                    UPDATE tasks
                    SET status = 'cancelled', finished_at = ?, error = ?
                    WHERE id = ? AND status = 'queued'
                    """,
                    (utcnow(), "cancelled before start", task_id),
                )
                return "cancelled"
            if status == "running":
                self._conn.execute(
                    "UPDATE tasks SET cancel_requested = 1 WHERE id = ? AND status = 'running'",
                    (task_id,),
                )
                return "cancel_requested"
            return status

    def retry(self, task_id: str) -> str | None:
        """Queue a new task with the same prompt and workspace. Returns the new id."""
        existing = self.get(task_id)
        if existing is None:
            return None
        return self.enqueue(
            existing.prompt,
            existing.workspace,
            existing.model,
            existing.max_steps,
        )

    def recover_stale(self, max_attempts: int) -> dict[str, int]:
        """Requeue tasks left running by a crash. Give up after max_attempts."""
        stats = {"requeued": 0, "failed": 0, "cancelled": 0}
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, attempts, cancel_requested FROM tasks WHERE status = 'running'"
            ).fetchall()
            now = utcnow()
            for row in rows:
                if row["cancel_requested"]:
                    self._conn.execute(
                        """
                        UPDATE tasks
                        SET status = 'cancelled', finished_at = ?, error = ?
                        WHERE id = ?
                        """,
                        (now, "cancelled while running", row["id"]),
                    )
                    stats["cancelled"] += 1
                elif row["attempts"] >= max_attempts:
                    self._conn.execute(
                        """
                        UPDATE tasks
                        SET status = 'failed', finished_at = ?, error = ?
                        WHERE id = ?
                        """,
                        (now, f"exceeded {max_attempts} recover attempts", row["id"]),
                    )
                    stats["failed"] += 1
                else:
                    self._conn.execute(
                        "UPDATE tasks SET status = 'queued', started_at = NULL WHERE id = ?",
                        (row["id"],),
                    )
                    stats["requeued"] += 1
        return stats

    def add_step(self, task_id: str, step_index: int, kind: str, name: str | None, content: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO steps (task_id, step_index, kind, name, content, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (task_id, step_index, kind, name, content[:100_000], utcnow()),
            )

    def list_steps(self, task_id: str) -> list[Step]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM steps WHERE task_id = ? ORDER BY id",
                (task_id,),
            ).fetchall()
        return [_step(row) for row in rows]

    def list_tasks(self, limit: int = 20, status: str | None = None) -> list[Task]:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [_task(row) for row in rows]

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) AS n FROM tasks GROUP BY status").fetchall()
        found = {row["status"]: row["n"] for row in rows}
        for status in _STATUSES:
            found.setdefault(status, 0)
        return found

    def prune(self, older_than_days: int) -> int:
        if older_than_days < 1:
            raise ValueError("older_than_days must be >= 1")
        cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        cutoff_s = cutoff.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id FROM tasks
                WHERE status IN ('succeeded', 'failed', 'cancelled')
                  AND finished_at IS NOT NULL
                  AND finished_at < ?
                """,
                (cutoff_s,),
            ).fetchall()
            ids = [row["id"] for row in rows]
            if not ids:
                return 0
            marks = ",".join("?" for _ in ids)
            self._conn.execute(f"DELETE FROM steps WHERE task_id IN ({marks})", ids)
            self._conn.execute(f"DELETE FROM tasks WHERE id IN ({marks})", ids)
        return len(ids)
