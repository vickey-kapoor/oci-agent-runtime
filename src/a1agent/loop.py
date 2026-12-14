"""One coding task: model turn, tool call, repeat until finish."""

from __future__ import annotations

import logging

from a1agent.model import ModelError, ModelResponse
from a1agent.sandbox import SubprocessSandbox, dispatch
from a1agent.store import Store, Task
from a1agent.util import clip

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a coding agent on a Linux ARM64 machine. "
    "Finish the user's task in the current workspace using tools. "
    "Paths are relative to the workspace. Read or list files before editing. "
    "Prefer small shell commands. "
    "When the task is done, call finish with a short summary and how to check it. "
    "If you are blocked, call finish and say why. "
    "Do not shut down the machine, format disks, or delete files outside the workspace."
)

NUDGE = "Call a tool to make progress, or call finish with a summary."

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List one directory inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative directory. Use . for the workspace root."}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative file path."}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or replace a text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "content": {"type": "string", "description": "Full new file contents."},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command with the workspace as the current directory.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command. Use relative paths."}},
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Stop the task and record a summary.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string", "description": "What changed and how to verify it."}},
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    },
]


def run_task(task: Task, client, sandbox: SubprocessSandbox, store: Store, max_tool_chars: int = 4000) -> bool:
    """Run one claimed task. Returns True when it finishes with a summary."""
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt},
    ]
    plain_replies = 0
    step_index = 0
    for _round in range(task.max_steps):
        current = store.get(task.id)
        if current is None:
            return False
        if current.cancel_requested or current.status != "running":
            store.mark_cancelled(task.id, "cancelled by user")
            return False
        try:
            response = client.complete(messages, TOOLS)
        except ModelError as exc:
            store.add_step(task.id, step_index, "error", "model", str(exc))
            store.fail(task.id, f"model error: {exc}")
            logger.warning("task %s model error: %s", task.id, exc)
            return False
        if not isinstance(response, ModelResponse):
            store.fail(task.id, "model client returned an unexpected response")
            return False
        store.add_step(task.id, step_index, "assistant", "model", _assistant_text(response))
        step_index += 1
        if not response.tool_calls:
            plain_replies += 1
            text = response.content.strip()
            if plain_replies >= 2 or _round == task.max_steps - 1:
                store.succeed(task.id, text or "(no summary)")
                return True
            messages.append({"role": "assistant", "content": response.content or ""})
            messages.append({"role": "user", "content": NUDGE})
            continue
        plain_replies = 0
        messages.append(response.assistant_message())
        summary = ""
        finished = False
        for call in response.tool_calls:
            if call.name == "finish":
                raw = call.arguments.get("summary", "")
                summary = raw if isinstance(raw, str) and raw else (response.content or "")
                output = summary or "(no summary)"
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
                store.add_step(task.id, step_index, "tool", "finish", output)
                step_index += 1
                finished = True
                break
            output = dispatch(sandbox, call.name, call.arguments)
            output = clip(output, max_tool_chars)
            if call.name == "run_command":
                command = call.arguments.get("command", "")
                shown = f"$ {command}\n{output}" if isinstance(command, str) else output
            else:
                shown = output
            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
            store.add_step(task.id, step_index, "tool", call.name, shown)
            step_index += 1
            logger.info("task %s tool %s", task.id, call.name)
        if finished:
            store.succeed(task.id, summary or "(no summary)")
            return True
    store.fail(task.id, f"stopped after {task.max_steps} steps without finish")
    return False


def _assistant_text(response: ModelResponse) -> str:
    if response.tool_calls:
        names = ", ".join(call.name for call in response.tool_calls)
        body = f"tool_calls: {names}"
        if response.content.strip():
            body = f"{body}\n{response.content.strip()}"
        return body
    return response.content
