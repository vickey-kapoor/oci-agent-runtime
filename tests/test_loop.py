from a1agent.loop import run_task
from a1agent.model import ModelError, ModelResponse, ToolCall
from a1agent.sandbox import SubprocessSandbox
from a1agent.store import Store


class Scripted:
    def __init__(self, steps):
        self.steps = list(steps)

    def complete(self, messages, tools=None):
        del messages, tools
        return self.steps.pop(0)


def _claimed(tmp_path, prompt, max_steps=8):
    store = Store(tmp_path / "agent.db")
    store.init()
    workspace = tmp_path / "ws"
    workspace.mkdir()
    task_id = store.enqueue(prompt, str(workspace), "mock", max_steps)
    task = store.claim(task_id)
    assert task is not None
    return store, SubprocessSandbox(workspace, timeout=10), task


def test_write_run_and_finish(tmp_path):
    store, sandbox, task = _claimed(tmp_path, "write hello")
    client = Scripted(
        [
            ModelResponse(
                "",
                [
                    ToolCall(
                        "1",
                        "write_file",
                        {"path": "hello.py", "content": "print('hello-from-sandbox')\n"},
                    )
                ],
            ),
            ModelResponse("", [ToolCall("2", "run_command", {"command": "python3 hello.py"})]),
            ModelResponse("", [ToolCall("3", "finish", {"summary": "printed hello-from-sandbox"})]),
        ]
    )
    assert run_task(task, client, sandbox, store) is True
    finished = store.get(task.id)
    assert finished.status == "succeeded"
    assert finished.result == "printed hello-from-sandbox"
    assert (tmp_path / "ws" / "hello.py").read_text(encoding="utf-8").startswith("print(")
    transcript = "\n".join(step.content for step in store.list_steps(task.id))
    assert "hello-from-sandbox" in transcript


def test_plain_text_finishes(tmp_path):
    store, sandbox, task = _claimed(tmp_path, "just talk", max_steps=4)
    assert run_task(task, Scripted([ModelResponse("all done", [])] * 2), sandbox, store) is True
    assert store.get(task.id).result == "all done"


def test_max_steps_and_cancel_and_model_error(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    store.init()
    workspace = tmp_path / "ws"
    workspace.mkdir()
    sandbox = SubprocessSandbox(workspace, timeout=5)

    looping = store.enqueue("loop", str(workspace), "mock", 2)
    task = store.claim(looping)
    client = Scripted([ModelResponse("", [ToolCall("1", "list_dir", {"path": "."})])] * 2)
    assert run_task(task, client, sandbox, store) is False
    assert "stopped after 2 steps" in store.get(looping).error

    cancelled = store.enqueue("stop", str(workspace), "mock", 4)
    task = store.claim(cancelled)
    store.request_cancel(cancelled)

    class Boom:
        def complete(self, messages, tools=None):
            raise AssertionError("model should not be called")

    assert run_task(task, Boom(), sandbox, store) is False
    assert store.get(cancelled).status == "cancelled"

    broken = store.enqueue("bad", str(workspace), "mock", 4)
    task = store.claim(broken)

    class Broken:
        def complete(self, messages, tools=None):
            raise ModelError("nope", status=401)

    assert run_task(task, Broken(), sandbox, store) is False
    assert "nope" in store.get(broken).error
