"""Container entrypoint: make /data writable, drop root, then exec the command."""

from __future__ import annotations

import os
import pwd
import sys
from pathlib import Path

_OWNED_FILES = (
    "agent.db",
    "agent.db-wal",
    "agent.db-shm",
    "keepalive.json",
    "keepalive.json.tmp",
    "worker.pid",
)


def prepare_data_dir(data: Path, uid: int | None = None, gid: int | None = None) -> None:
    data.mkdir(parents=True, exist_ok=True)
    workspaces = data / "workspaces"
    workspaces.mkdir(parents=True, exist_ok=True)
    if uid is None or gid is None:
        return
    os.chown(data, uid, gid)
    os.chmod(data, 0o775)
    os.chown(workspaces, uid, gid)
    os.chmod(workspaces, 0o775)
    for name in _OWNED_FILES:
        path = data / name
        if path.exists():
            os.chown(path, uid, gid)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit("entrypoint requires a command")
    data = Path(os.environ.get("A1_DATA_DIR", "/data"))
    if os.geteuid() == 0:
        user = pwd.getpwnam(os.environ.get("A1_RUN_USER", "agent"))
        prepare_data_dir(data, user.pw_uid, user.pw_gid)
        os.setgid(user.pw_gid)
        os.setuid(user.pw_uid)
    else:
        prepare_data_dir(data)
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    main()
