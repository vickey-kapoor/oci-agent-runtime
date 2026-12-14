import os
from pathlib import Path

from a1agent.cli import main
from a1agent.config import load_config
from a1agent.pidfile import acquire_pidfile, release_pidfile
from a1agent.store import Store
from a1agent.worker import build_client


def test_enqueue_worker_records_sandbox_output():
    assert main(["enqueue", "please echo"]) == 0
    assert main(["worker", "--once"]) == 0
    config = load_config()
    store = Store(config.db_path)
    tasks = store.list_tasks()
    assert tasks[0].status == "succeeded"
    assert "a1agent-ok" in tasks[0].result
    transcript = "\n".join(step.content for step in store.list_steps(tasks[0].id))
    assert "a1agent-ok" in transcript
    assert main(["status"]) == 0
    beat = Path(os.environ["A1_KEEPALIVE_PATH"]).read_text(encoding="utf-8")
    assert '"buffer_bytes": 1048576' in beat
    assert main(["worker", "--once"]) == 0
    store.close()


def test_run_foreground_does_not_start_keepalive(capsys):
    assert main(["run", "say hello"]) == 0
    output = capsys.readouterr().out
    assert "mock agent finished" in output
    assert "a1agent-ok" in output
    assert not Path(os.environ["A1_KEEPALIVE_PATH"]).exists()


def test_run_queues_when_worker_holds_the_lock():
    config = load_config()
    acquire_pidfile(config.pidfile)
    try:
        assert main(["worker", "--once"]) == 1
        assert main(["run", "queued while worker is up"]) == 0
    finally:
        release_pidfile(config.pidfile)
    store = Store(config.db_path)
    tasks = store.list_tasks()
    assert tasks[0].status == "queued"
    assert tasks[0].prompt == "queued while worker is up"
    store.close()


def test_cancel_retry_and_missing_key(capsys):
    assert main(["enqueue", "later"]) == 0
    task_id = capsys.readouterr().out.strip()
    assert main(["cancel", task_id]) == 0
    assert capsys.readouterr().out.strip() == "cancelled"
    assert main(["retry", task_id]) == 0
    new_id = capsys.readouterr().out.strip()
    assert new_id and new_id != task_id
    assert main(["show", "does-not-exist"]) == 1

    groq = load_config(environ={"A1_LLM_PROVIDER": "groq"})
    try:
        build_client(groq)
    except SystemExit as exc:
        assert "API key" in str(exc)
    else:
        raise AssertionError("missing Groq key should exit")
