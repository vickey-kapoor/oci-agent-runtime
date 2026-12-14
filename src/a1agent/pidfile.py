"""Single-worker lock.

The lock records the pid and a per-process token. A container restart often
reuses pid 1, so a stale file whose pid is alive but whose token is ours
from a previous life must not block startup. A live process whose command
line contains `a1agent` does block startup, which keeps a second worker from
allocating another multi-gigabyte keepalive buffer.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

_TOKEN = uuid.uuid4().hex


class WorkerAlreadyRunning(Exception):
    def __init__(self, pid: int, path: Path):
        super().__init__(f"worker already running (pid {pid}, lock {path})")
        self.pid = pid
        self.path = path


def other_worker_pid(path: Path) -> int | None:
    parsed = _read(path)
    if parsed is None:
        return None
    pid, token = parsed
    if pid == os.getpid() and token == _TOKEN:
        return pid
    if pid == os.getpid():
        return None
    if _is_other_worker(pid):
        return pid
    return None


def acquire_pidfile(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    holder = other_worker_pid(path)
    if holder is not None:
        raise WorkerAlreadyRunning(holder, path)
    path.write_text(f"{os.getpid()} {_TOKEN}\n", encoding="utf-8")


def release_pidfile(path: Path) -> None:
    parsed = _read(path)
    if parsed is None:
        return
    pid, token = parsed
    if pid == os.getpid() and token == _TOKEN:
        path.unlink(missing_ok=True)


def _read(path: Path) -> tuple[int, str] | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text:
        return None
    pid_text, _, token = text.partition(" ")
    if not pid_text.isdigit():
        return None
    return int(pid_text), token


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    else:
        return True


def _is_other_worker(pid: int) -> bool:
    if pid == os.getpid() or not _pid_alive(pid):
        return False
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return True
    text = raw.replace(b"\x00", b" ").decode("utf-8", errors="ignore")
    if not text.strip():
        return True
    return "a1agent" in text
