"""Command line for the queue and the always-on worker."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import uuid
from pathlib import Path

from a1agent import __version__
from a1agent.config import Config, load_config
from a1agent.keepalive import read_heartbeat
from a1agent.pidfile import WorkerAlreadyRunning, acquire_pidfile, other_worker_pid, release_pidfile
from a1agent.store import AmbiguousTaskId, Store
from a1agent.worker import build_client, run_worker, safe_execute

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        config = load_config()
        return _HANDLERS[args.cmd](config, args)
    except WorkerAlreadyRunning as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="a1agent",
        description="Lightweight coding agent for an always-on ARM VM",
    )
    parser.add_argument("--version", action="version", version=f"a1agent {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    enqueue = sub.add_parser("enqueue", help="add a task to the queue")
    enqueue.add_argument("prompt")
    enqueue.add_argument("--workspace", help="directory to use; default is a fresh folder per task")
    enqueue.add_argument("--max-steps", type=int)

    worker = sub.add_parser("worker", help="process the queue until stopped")
    worker.add_argument("--once", action="store_true", help="process one task if one is queued, then exit")
    worker.add_argument("--verbose", action="store_true")

    run = sub.add_parser("run", help="enqueue a task and process it in the foreground")
    run.add_argument("prompt")
    run.add_argument("--workspace")
    run.add_argument("--max-steps", type=int)
    run.add_argument("--verbose", action="store_true")

    sub.add_parser("status", help="show queue counts and the keepalive heartbeat")

    tasks = sub.add_parser("tasks", help="list recent tasks")
    tasks.add_argument("--limit", type=int, default=20)
    tasks.add_argument("--status", choices=("queued", "running", "succeeded", "failed", "cancelled"))

    show = sub.add_parser("show", help="print one task and its transcript")
    show.add_argument("task_id")

    cancel = sub.add_parser("cancel", help="cancel a queued task, or ask a running task to stop")
    cancel.add_argument("task_id")

    retry = sub.add_parser("retry", help="queue a new task with the same prompt and workspace")
    retry.add_argument("task_id")

    sub.add_parser("recover", help="requeue tasks left running by a crash")

    prune = sub.add_parser("prune", help="delete finished tasks older than the retain window")
    prune.add_argument("--days", type=int)
    return parser


def _open_store(config: Config) -> Store:
    config.data_dir.mkdir(parents=True, exist_ok=True)
    config.workspace_root.mkdir(parents=True, exist_ok=True)
    store = Store(config.db_path)
    store.init()
    return store


def _create_task(config: Config, prompt: str, workspace: str | None, max_steps: int | None) -> tuple[Store, str]:
    store = _open_store(config)
    task_id = uuid.uuid4().hex
    if workspace:
        path = Path(workspace).expanduser().resolve()
    else:
        path = config.workspace_root / task_id
    path.mkdir(parents=True, exist_ok=True)
    (path / ".tmp").mkdir(exist_ok=True)
    steps = max_steps if max_steps is not None else config.max_steps
    store.enqueue(prompt, str(path), config.model, steps, task_id=task_id)
    return store, task_id


def _load_task(store: Store, task_id: str):
    try:
        task = store.resolve(task_id)
    except AmbiguousTaskId:
        print(f"{task_id} matches more than one task; pass a longer prefix", file=sys.stderr)
        return None
    if task is None:
        print("task not found", file=sys.stderr)
    return task


def cmd_enqueue(config: Config, args: argparse.Namespace) -> int:
    try:
        _store, task_id = _create_task(config, args.prompt, args.workspace, args.max_steps)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(task_id)
    return 0


def cmd_worker(config: Config, args: argparse.Namespace) -> int:
    _setup_logging(args.verbose)
    client = build_client(config)
    store = _open_store(config)
    stop = threading.Event()
    previous_int = signal.getsignal(signal.SIGINT)
    previous_term = signal.getsignal(signal.SIGTERM)

    def handle(signum, _frame):
        logger.info("received signal %s, stopping after the current step", signum)
        stop.set()

    on_main = threading.current_thread() is threading.main_thread()
    if on_main:
        signal.signal(signal.SIGINT, handle)
        signal.signal(signal.SIGTERM, handle)
    acquired = False
    try:
        acquire_pidfile(config.pidfile)
        acquired = True
        return run_worker(config, store, client, stop, once=args.once)
    finally:
        if on_main:
            signal.signal(signal.SIGINT, previous_int)
            signal.signal(signal.SIGTERM, previous_term)
        if acquired:
            release_pidfile(config.pidfile)
        store.close()


def cmd_run(config: Config, args: argparse.Namespace) -> int:
    _setup_logging(args.verbose)
    holder = other_worker_pid(config.pidfile)
    try:
        store, task_id = _create_task(config, args.prompt, args.workspace, args.max_steps)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if holder is not None:
        print(task_id)
        print(f"worker is running (pid {holder}); task was queued", file=sys.stderr)
        store.close()
        return 0
    client = build_client(config)
    task = store.claim(task_id)
    if task is None:
        print(task_id)
        print("task was claimed by another worker", file=sys.stderr)
        store.close()
        return 0
    ok = safe_execute(config, store, client, task)
    fresh = store.get(task_id)
    store.close()
    print(task_id)
    if fresh and fresh.result:
        print(fresh.result)
    elif fresh and fresh.error:
        print(fresh.error, file=sys.stderr)
    return 0 if ok else 1


def cmd_status(config: Config, args: argparse.Namespace) -> int:
    del args
    store = _open_store(config)
    counts = store.counts()
    store.close()
    print(f"provider: {config.provider}")
    print(f"model: {config.model}")
    print(f"sandbox: {config.sandbox}")
    print(f"db: {config.db_path}")
    print(
        "tasks: "
        + " ".join(f"{name}={counts.get(name, 0)}" for name in ("queued", "running", "succeeded", "failed", "cancelled"))
    )
    beat = read_heartbeat(config.keepalive_path)
    if beat is None:
        print("keepalive: no heartbeat yet")
        return 0
    buffer_mb = int(beat.get("buffer_bytes") or 0) / (1024 * 1024)
    print(
        "keepalive: "
        f"running={beat.get('running')} "
        f"buffer_mb={buffer_mb:.0f} "
        f"rss_bytes={beat.get('rss_bytes')} "
        f"ticks={beat.get('ticks')} "
        f"at={beat.get('iso')}"
    )
    return 0


def cmd_tasks(config: Config, args: argparse.Namespace) -> int:
    store = _open_store(config)
    rows = store.list_tasks(limit=args.limit, status=args.status)
    store.close()
    if not rows:
        print("(no tasks)")
        return 0
    for task in rows:
        prompt = " ".join(task.prompt.split())
        if len(prompt) > 60:
            prompt = prompt[:57] + "..."
        print(f"{task.id}  {task.status:<10}  {task.created_at}  {prompt}")
    return 0


def cmd_show(config: Config, args: argparse.Namespace) -> int:
    store = _open_store(config)
    task = _load_task(store, args.task_id)
    if task is None:
        store.close()
        return 1
    print(f"id: {task.id}")
    print(f"status: {task.status}")
    print(f"model: {task.model}")
    print(f"workspace: {task.workspace}")
    print(f"created: {task.created_at}")
    print(f"started: {task.started_at}")
    print(f"finished: {task.finished_at}")
    print(f"attempts: {task.attempts}")
    print("prompt:")
    print(task.prompt)
    if task.result:
        print("result:")
        print(task.result)
    if task.error:
        print("error:")
        print(task.error)
    for step in store.list_steps(task.id):
        label = step.name or step.kind
        print(f"--- step {step.step_index} {step.kind} {label}")
        print(step.content[:4000])
    store.close()
    return 0


def cmd_cancel(config: Config, args: argparse.Namespace) -> int:
    store = _open_store(config)
    task = _load_task(store, args.task_id)
    if task is None:
        store.close()
        return 1
    outcome = store.request_cancel(task.id)
    store.close()
    print(outcome)
    return 0 if outcome in {"cancelled", "cancel_requested"} else 1


def cmd_retry(config: Config, args: argparse.Namespace) -> int:
    store = _open_store(config)
    task = _load_task(store, args.task_id)
    if task is None:
        store.close()
        return 1
    new_id = store.retry(task.id)
    store.close()
    if new_id is None:
        print("task not found", file=sys.stderr)
        return 1
    print(new_id)
    return 0


def cmd_recover(config: Config, args: argparse.Namespace) -> int:
    del args
    store = _open_store(config)
    stats = store.recover_stale(config.max_recover_attempts)
    store.close()
    print(
        f"requeued={stats['requeued']} failed={stats['failed']} cancelled={stats['cancelled']}"
    )
    return 0


def cmd_prune(config: Config, args: argparse.Namespace) -> int:
    store = _open_store(config)
    days = args.days if args.days is not None else config.retain_days
    try:
        removed = store.prune(days)
    except ValueError as exc:
        store.close()
        print(str(exc), file=sys.stderr)
        return 1
    store.close()
    print(f"pruned={removed}")
    return 0


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stderr,
    )


_HANDLERS = {
    "enqueue": cmd_enqueue,
    "worker": cmd_worker,
    "run": cmd_run,
    "status": cmd_status,
    "tasks": cmd_tasks,
    "show": cmd_show,
    "cancel": cmd_cancel,
    "retry": cmd_retry,
    "recover": cmd_recover,
    "prune": cmd_prune,
}
