"""Queue worker. Claims one task at a time and keeps the VM awake."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from a1agent.config import Config
from a1agent.keepalive import KeepAlive
from a1agent.loop import run_task
from a1agent.model import MockModel, ModelClient
from a1agent.sandbox import DockerSandbox, SubprocessSandbox
from a1agent.store import Store, Task

logger = logging.getLogger(__name__)


def build_client(config: Config):
    if config.provider == "mock":
        logger.warning("A1_LLM_PROVIDER=mock; tasks run a local echo, not a live model")
        return MockModel()
    if not config.api_key:
        raise SystemExit(
            f"No API key for provider {config.provider}. "
            "Set A1_LLM_API_KEY or the provider key named in .env.example."
        )
    return ModelClient(
        base_url=config.base_url,
        api_key=config.api_key,
        model=config.model,
        provider=config.provider,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        timeout=config.llm_timeout,
        referer=config.openrouter_referer,
        title=config.openrouter_title,
        reasoning_effort=config.groq_reasoning_effort,
    )


def build_sandbox(config: Config, workspace: Path) -> SubprocessSandbox:
    if config.sandbox == "docker":
        return DockerSandbox(
            workspace,
            timeout=config.command_timeout,
            image=config.docker_image,
            max_output=config.max_tool_chars,
        )
    return SubprocessSandbox(workspace, timeout=config.command_timeout, max_output=config.max_tool_chars)


def execute_task(config: Config, store: Store, client, task: Task) -> bool:
    sandbox = build_sandbox(config, Path(task.workspace))
    return run_task(task, client, sandbox, store, max_tool_chars=config.max_tool_chars)


def run_worker(
    config: Config,
    store: Store,
    client,
    stop: threading.Event,
    once: bool = False,
) -> int:
    logger.info("worker starting %s", config.for_log())
    recovered = store.recover_stale(config.max_recover_attempts)
    if any(recovered.values()):
        logger.info("recovered stale tasks %s", recovered)
    pruned = store.prune(config.retain_days)
    if pruned:
        logger.info("pruned %s old tasks", pruned)

    keepalive = KeepAlive(config.keepalive_mb, config.keepalive_interval, config.keepalive_path)
    keepalive.start()
    last_prune = time.monotonic()
    exit_code = 0
    try:
        if once:
            task = store.claim_next()
            if task is None:
                logger.info("queue empty")
                return 0
            return 0 if safe_execute(config, store, client, task) else 1
        while not stop.is_set():
            try:
                task = store.claim_next()
            except Exception:
                logger.exception("failed to claim a task")
                stop.wait(config.poll_interval)
                continue
            if task is None:
                if time.monotonic() - last_prune > 86400:
                    removed = store.prune(config.retain_days)
                    last_prune = time.monotonic()
                    if removed:
                        logger.info("pruned %s old tasks", removed)
                stop.wait(config.poll_interval)
                continue
            safe_execute(config, store, client, task)
    finally:
        keepalive.stop()
    return exit_code


def safe_execute(config: Config, store: Store, client, task: Task) -> bool:
    logger.info("task %s started", task.id)
    try:
        ok = execute_task(config, store, client, task)
    except Exception as exc:
        logger.exception("task %s crashed", task.id)
        store.fail(task.id, f"internal error: {exc}")
        return False
    logger.info("task %s finished ok=%s", task.id, ok)
    return ok
