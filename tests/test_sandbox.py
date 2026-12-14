import shlex
import time

import pytest

from a1agent.sandbox import (
    DockerSandbox,
    SandboxError,
    SubprocessSandbox,
    blocked_reason,
    dispatch,
    docker_argv,
)


def test_file_tools_stay_inside_the_workspace(tmp_path):
    root = tmp_path / "ws"
    sandbox = SubprocessSandbox(root, timeout=5)
    assert sandbox.write_file("sub/a.txt", "hello world\n") == "wrote 12 bytes to sub/a.txt"
    assert sandbox.read_file("sub/a.txt") == "hello world\n"
    assert "sub/" in sandbox.list_dir(".")
    with pytest.raises(SandboxError):
        sandbox.write_file("../outside.txt", "nope")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("nope", encoding="utf-8")
    (root / "link").symlink_to(outside)
    with pytest.raises(SandboxError):
        sandbox.read_file("link/secret.txt")
    assert dispatch(sandbox, "nope", {}).startswith("error:")


def test_command_scrubs_secrets_and_times_out(tmp_path, monkeypatch):
    monkeypatch.setenv("A1_LLM_API_KEY", "secret-value-should-not-leak")
    monkeypatch.setenv("GROQ_API_KEY", "secret-value-should-not-leak")
    root = tmp_path / "ws"
    sandbox = SubprocessSandbox(root, timeout=0.4, max_output=2000)
    script = (
        "import os; "
        "print(os.environ.get('A1_LLM_API_KEY')); "
        "print(os.environ.get('GROQ_API_KEY')); "
        "print(os.environ['HOME'])"
    )
    output = sandbox.run_command("python3 -c " + shlex.quote(script))
    assert "secret-value-should-not-leak" not in output
    assert "None" in output
    assert str(root) in output
    started = time.monotonic()
    timed = sandbox.run_command("sleep 5")
    assert time.monotonic() - started < 2
    assert "timeout" in timed


def test_denylist(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    assert blocked_reason("echo hello") is None
    assert blocked_reason("echo shutdown") is None
    assert blocked_reason("echo hi; shutdown -h now") is not None
    assert blocked_reason("sudo reboot") is not None
    assert blocked_reason("systemctl poweroff") is not None
    assert "root" in blocked_reason("rm -rf /")
    assert blocked_reason("rm -rf ./build", root) is None
    assert blocked_reason("rm -rf ../..", root) is not None
    assert blocked_reason("rm /etc/passwd", root) is not None
    assert "disk" in blocked_reason("dd if=/dev/zero of=/dev/sda")
    assert "fork" in blocked_reason(":(){ :|:& };:")
    sandbox = SubprocessSandbox(root, timeout=5)
    assert sandbox.run_command("shutdown -h now").startswith("blocked:")


def test_docker_argv_and_blocked_command_does_not_run(tmp_path):
    root = tmp_path / "ws"
    argv = docker_argv(root, "python:3.12-slim-bookworm", "echo hi", 1000, 1000)
    assert argv[0] == "docker"
    assert argv[argv.index("--network") + 1] == "none"
    assert "echo hi" in argv
    assert f"{root}:/work" in argv
    calls = []

    def runner(*args, **kwargs):
        calls.append(args)
        raise AssertionError("docker should not start")

    sandbox = DockerSandbox(root, timeout=5, image="alpine", runner=runner)
    assert sandbox.run_command("reboot").startswith("blocked:")
    assert calls == []
