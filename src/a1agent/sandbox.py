"""Workspace sandbox.

The subprocess sandbox pins file tools to the task directory, scrubs secrets
from the child environment, applies a timeout, and refuses a short list of
destructive commands. A shell command can still bypass that list. Treat it as
a workspace boundary. Use DockerSandbox when a task should run in a separate
container with no network and only the workspace mounted.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, Callable

from a1agent.util import clip

_FILE_BLOCKS = 512 * 1024  # ulimit -f units are KiB, so this is 512 MiB
_ENV_KEEP = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ", "USER", "LOGNAME")
_DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
_POWER = {"shutdown", "reboot", "poweroff", "halt"}


class SandboxError(Exception):
    pass


def scrubbed_env(workspace: Path) -> dict[str, str]:
    env = {key: os.environ[key] for key in _ENV_KEEP if os.environ.get(key)}
    env.setdefault("PATH", _DEFAULT_PATH)
    env["HOME"] = str(workspace)
    env["TMPDIR"] = str(workspace / ".tmp")
    env["PWD"] = str(workspace)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def blocked_reason(command: str, workspace: Path | None = None) -> str | None:
    """Best-effort refusal of a few host-destroying commands. Not a jail."""
    if ":()" in command and "{" in command:
        return "refusing a fork bomb"
    for segment in _segments(command):
        try:
            tokens = shlex.split(segment, posix=True)
        except ValueError:
            continue
        reason = _blocked_tokens(tokens, workspace)
        if reason:
            return reason
    return None


def docker_argv(root: Path, image: str, command: str, uid: int, gid: int) -> list[str]:
    return [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--memory",
        "512m",
        "--pids-limit",
        "128",
        "-v",
        f"{root}:/work",
        "-w",
        "/work",
        "--user",
        f"{uid}:{gid}",
        image,
        "sh",
        "-c",
        command,
    ]


class SubprocessSandbox:
    def __init__(self, root: Path, timeout: float, max_output: int = 4000):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / ".tmp").mkdir(exist_ok=True)
        self.timeout = timeout
        self.max_output = max_output

    def resolve(self, path: str) -> Path:
        if not path or path == ".":
            return self.root
        candidate = Path(path)
        resolved = candidate.resolve() if candidate.is_absolute() else (self.root / candidate).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise SandboxError(f"path escapes workspace: {path}") from exc
        return resolved

    def run_command(self, command: str) -> str:
        reason = blocked_reason(command, self.root)
        if reason:
            return f"blocked: {reason}"
        wrapped = f"ulimit -f {_FILE_BLOCKS}; {command}"
        try:
            completed = subprocess.run(
                ["sh", "-c", wrapped],
                cwd=self.root,
                env=scrubbed_env(self.root),
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return format_output(
                "timeout",
                _as_text(exc.stdout),
                (_as_text(exc.stderr) + f"\ncommand timed out after {self.timeout:g}s").strip(),
                self.max_output,
            )
        return format_output(completed.returncode, completed.stdout, completed.stderr, self.max_output)

    def write_file(self, path: str, content: str) -> str:
        target = self.resolve(path)
        if target.is_dir():
            raise SandboxError(f"path is a directory: {path}")
        encoded = content.encode("utf-8")
        if len(encoded) > 1_000_000:
            raise SandboxError("refusing to write more than 1 MB")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        relative = target.relative_to(self.root)
        return f"wrote {len(encoded)} bytes to {relative}"

    def read_file(self, path: str) -> str:
        target = self.resolve(path)
        if not target.is_file():
            raise SandboxError(f"not a file: {path}")
        data = target.read_bytes()
        if b"\x00" in data[:1024]:
            return f"binary file ({len(data)} bytes), not shown"
        text = data.decode("utf-8", errors="replace")
        if len(text) > self.max_output:
            return clip(text, self.max_output) + f"\n({len(text)} chars total)"
        return text

    def list_dir(self, path: str = ".") -> str:
        target = self.resolve(path or ".")
        if not target.is_dir():
            raise SandboxError(f"not a directory: {path}")
        children = sorted(target.iterdir(), key=lambda item: item.name)
        lines = [child.name + ("/" if child.is_dir() else "") for child in children[:200]]
        if not lines:
            return "(empty)"
        if len(children) > 200:
            lines.append(f"... {len(children) - 200} more")
        return "\n".join(lines)


class DockerSandbox(SubprocessSandbox):
    """Run shell commands in a throwaway container. File tools stay on the host workspace."""

    def __init__(
        self,
        root: Path,
        timeout: float,
        image: str,
        max_output: int = 4000,
        runner: Callable[..., Any] | None = None,
        uid: int | None = None,
        gid: int | None = None,
    ):
        super().__init__(root, timeout, max_output)
        self.image = image
        self._runner = runner or subprocess.run
        self._uid = os.getuid() if uid is None else uid
        self._gid = os.getgid() if gid is None else gid

    def run_command(self, command: str) -> str:
        reason = blocked_reason(command, self.root)
        if reason:
            return f"blocked: {reason}"
        argv = docker_argv(self.root, self.image, command, self._uid, self._gid)
        try:
            completed = self._runner(
                argv,
                capture_output=True,
                text=True,
                timeout=self.timeout + 5,
            )
        except subprocess.TimeoutExpired as exc:
            return format_output(
                "timeout",
                _as_text(exc.stdout),
                (_as_text(exc.stderr) + f"\ncommand timed out after {self.timeout:g}s").strip(),
                self.max_output,
            )
        except FileNotFoundError:
            return "error: docker is not installed"
        return format_output(completed.returncode, completed.stdout, completed.stderr, self.max_output)


def dispatch(sandbox: SubprocessSandbox, name: str, arguments: dict) -> str:
    try:
        if name == "run_command":
            command = arguments.get("command")
            if not isinstance(command, str) or not command.strip():
                return "error: command must be a non-empty string"
            return sandbox.run_command(command)
        if name == "write_file":
            path = arguments.get("path")
            content = arguments.get("content")
            if not isinstance(path, str) or not isinstance(content, str):
                return "error: path and content must be strings"
            return sandbox.write_file(path, content)
        if name == "read_file":
            path = arguments.get("path")
            if not isinstance(path, str) or not path:
                return "error: path must be a non-empty string"
            return sandbox.read_file(path)
        if name == "list_dir":
            path = arguments.get("path", ".")
            if not isinstance(path, str):
                return "error: path must be a string"
            return sandbox.list_dir(path)
        if name == "finish":
            summary = arguments.get("summary", "")
            return summary if isinstance(summary, str) else ""
        return f"error: unknown tool {name}"
    except SandboxError as exc:
        return f"error: {exc}"


def format_output(exit_code: object, stdout: str, stderr: str, limit: int) -> str:
    budget = max(200, limit // 2)
    return (
        f"exit_code: {exit_code}\n"
        f"stdout:\n{clip(stdout or '', budget)}\n"
        f"stderr:\n{clip(stderr or '', budget)}"
    )


def _as_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _segments(command: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    for char in command:
        if quote:
            buf.append(char)
            if char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
            buf.append(char)
            continue
        if char in {";", "|", "&", "\n"}:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(char)
    parts.append("".join(buf))
    return parts


def _blocked_tokens(tokens: list[str], workspace: Path | None) -> str | None:
    index = 0
    while index < len(tokens) and _is_assignment(tokens[index]):
        index += 1
    if index >= len(tokens):
        return None
    if os.path.basename(tokens[index]) == "sudo":
        index += 1
        while index < len(tokens) and tokens[index].startswith("-"):
            index += 1
    if index >= len(tokens):
        return None
    base = os.path.basename(tokens[index])
    rest = tokens[index + 1 :]
    if base in _POWER:
        return "refusing to power off or reboot the host"
    if base == "systemctl" and any(arg in _POWER for arg in rest):
        return "refusing to power off or reboot the host"
    if base == "mkfs" or base.startswith("mkfs."):
        return "refusing to format a filesystem"
    if base == "dd" and any(arg.startswith("of=/dev/") for arg in rest):
        return "refusing to write a disk device with dd"
    if base == "rm":
        return _blocked_rm(rest, workspace)
    return None


def _is_assignment(token: str) -> bool:
    if "=" not in token or token.startswith("="):
        return False
    name = token.split("=", 1)[0]
    return re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name) is not None


def _blocked_rm(rest: list[str], workspace: Path | None) -> str | None:
    paths: list[str] = []
    for arg in rest:
        if arg == "--":
            continue
        if arg.startswith("-") and arg != "-":
            continue
        paths.append(arg)
    for path in paths:
        if path in {"/", "/*"}:
            return "refusing to delete the filesystem root"
        if workspace is None:
            if path.startswith("/"):
                return "refusing to delete an absolute path"
            continue
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = workspace / candidate
        try:
            candidate.resolve().relative_to(workspace.resolve())
        except ValueError:
            return "refusing to delete outside the workspace"
    return None
