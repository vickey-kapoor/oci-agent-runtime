import pytest

from a1agent.store import AmbiguousTaskId, Store


def _store(tmp_path) -> Store:
    store = Store(tmp_path / "agent.db")
    store.init()
    return store


def test_enqueue_claim_order_and_finish(tmp_path):
    store = _store(tmp_path)
    first = store.enqueue("one", "/tmp/one", "mock", 4, task_id="task-first")
    second = store.enqueue("two", "/tmp/two", "mock", 4, task_id="task-second")
    store._conn.execute(
        "UPDATE tasks SET created_at = ? WHERE id = ?",
        ("2020-01-02T00:00:00.000000Z", first),
    )
    store._conn.execute(
        "UPDATE tasks SET created_at = ? WHERE id = ?",
        ("2020-01-01T00:00:00.000000Z", second),
    )
    claimed = store.claim_next()
    assert claimed is not None
    assert claimed.id == second
    assert claimed.attempts == 1
    assert store.claim_next().id == first
    assert store.claim_next() is None
    store.succeed(second, "done")
    assert store.get(second).status == "succeeded"
    assert store.get(second).result == "done"
    assert store.counts()["succeeded"] == 1
    assert store.counts()["running"] == 1


def test_cancel_recover_retry_and_prune(tmp_path):
    store = _store(tmp_path)
    queued = store.enqueue("later", "/tmp/later", "mock", 4, task_id="queued-task")
    assert store.request_cancel(queued) == "cancelled"
    assert store.claim_next() is None

    running = store.enqueue("work", "/tmp/work", "mock", 4, task_id="running-task")
    assert store.claim(running) is not None
    assert store.request_cancel(running) == "cancel_requested"
    assert store.get(running).cancel_requested

    crashed = store.enqueue("crash", "/tmp/crash", "mock", 4, task_id="crashed-task")
    assert store.claim(crashed) is not None
    stats = store.recover_stale(max_attempts=3)
    assert stats["cancelled"] == 1
    assert stats["requeued"] == 1
    assert store.get(running).status == "cancelled"
    assert store.get(crashed).status == "queued"

    assert store.claim(crashed) is not None
    again = store.recover_stale(max_attempts=1)
    assert again["failed"] == 1
    assert store.get(crashed).status == "failed"

    retried = store.retry(crashed)
    assert retried is not None
    assert retried != crashed
    assert store.get(retried).prompt == "crash"
    assert store.get(retried).status == "queued"
    assert store.claim(retried) is not None
    store.succeed(retried, "ok")
    store._conn.execute(
        "UPDATE tasks SET finished_at = ? WHERE id = ?",
        ("2000-01-01T00:00:00.000000Z", retried),
    )
    fresh = store.enqueue("keep", "/tmp/keep", "mock", 4, task_id="fresh-task")
    store.claim(fresh)
    store.succeed(fresh, "still here")
    assert store.prune(30) == 1
    assert store.get(retried) is None
    assert store.get(fresh) is not None


def test_prefix_and_steps(tmp_path):
    store = _store(tmp_path)
    store.enqueue("a", "/tmp/a", "mock", 4, task_id="abc111")
    store.enqueue("b", "/tmp/b", "mock", 4, task_id="abc222")
    with pytest.raises(AmbiguousTaskId):
        store.resolve("abc")
    assert store.resolve("abc111").prompt == "a"
    store.add_step("abc111", 0, "tool", "run_command", "hello")
    steps = store.list_steps("abc111")
    assert steps[0].content == "hello"
    assert store.resolve("missing") is None
