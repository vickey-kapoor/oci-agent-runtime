import os
import subprocess
import sys

import pytest

from a1agent.pidfile import WorkerAlreadyRunning, acquire_pidfile, other_worker_pid, release_pidfile


def test_lock_release_and_stale_pid(tmp_path):
    path = tmp_path / "worker.pid"
    acquire_pidfile(path)
    with pytest.raises(WorkerAlreadyRunning):
        acquire_pidfile(path)
    assert other_worker_pid(path) == os.getpid()
    release_pidfile(path)
    assert not path.exists()

    path.write_text("2000000000 stale\n", encoding="utf-8")
    acquire_pidfile(path)
    assert path.read_text(encoding="utf-8").startswith(f"{os.getpid()} ")
    release_pidfile(path)

    path.write_text(f"{os.getpid()} previous-container\n", encoding="utf-8")
    acquire_pidfile(path)
    release_pidfile(path)
    assert not path.exists()


def test_live_other_process_blocks(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "a1agent"])
    path = tmp_path / "worker.pid"
    path.write_text(f"{proc.pid} someoneelse\n", encoding="utf-8")
    try:
        with pytest.raises(WorkerAlreadyRunning) as caught:
            acquire_pidfile(path)
        assert caught.value.pid == proc.pid
    finally:
        proc.kill()
        proc.wait(timeout=5)
