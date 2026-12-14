"""Environment configuration.

Process environment wins over the `.env` file. Blank values fall through to
the provider default so an empty `A1_LLM_MODEL=` in Compose is safe.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

# About 2.5 GiB: inside the 2–3 GB band that keeps an Always Free A1 VM looking used.
DEFAULT_KEEPALIVE_MB = 2560
MAX_KEEPALIVE_MB = 8192

PROVIDERS: dict[str, dict[str, object]] = {
    "groq": {
        # Free-tier chat model as of December 2026. llama-3.3-70b-versatile
        # was removed from Groq's free tier on 2026-08-16.
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "openai/gpt-oss-20b",
        "key_envs": ("A1_LLM_API_KEY", "GROQ_API_KEY"),
    },
    "openrouter": {
        # Router that stays on free models and keeps tool-calling support.
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "openrouter/free",
        "key_envs": ("A1_LLM_API_KEY", "OPENROUTER_API_KEY"),
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "key_envs": ("A1_LLM_API_KEY", "OPENAI_API_KEY"),
    },
    "mock": {
        "base_url": "",
        "default_model": "mock",
        "key_envs": (),
    },
}


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE file. Missing files yield an empty dict."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def _lookup(key: str, file_env: Mapping[str, str], env: Mapping[str, str], default: str = "") -> str:
    if key in env and env[key] != "":
        return env[key]
    if key in file_env and file_env[key] != "":
        return file_env[key]
    return default


def _require_int(value: str, name: str) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise SystemExit(f"{name} must be an integer, got {value!r}") from exc


def _require_float(value: str, name: str) -> float:
    try:
        return float(value)
    except ValueError as exc:
        raise SystemExit(f"{name} must be a number, got {value!r}") from exc


def _resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


@dataclass(frozen=True)
class Config:
    provider: str
    base_url: str
    api_key: str
    model: str
    data_dir: Path
    db_path: Path
    workspace_root: Path
    max_steps: int
    command_timeout: float
    poll_interval: float
    keepalive_mb: int
    keepalive_interval: float
    keepalive_path: Path
    sandbox: str
    docker_image: str
    retain_days: int
    openrouter_referer: str
    openrouter_title: str
    temperature: float
    max_tokens: int
    max_tool_chars: int
    llm_timeout: float
    pidfile: Path
    max_recover_attempts: int
    groq_reasoning_effort: str

    def for_log(self) -> dict[str, object]:
        """Fields that are safe to write to the log. The API key is never included."""
        return {
            "provider": self.provider,
            "base_url": self.base_url or "(mock)",
            "model": self.model,
            "api_key": "set" if self.api_key else "missing",
            "sandbox": self.sandbox,
            "keepalive_mb": self.keepalive_mb,
            "db_path": str(self.db_path),
        }


def load_config(
    environ: Mapping[str, str] | None = None,
    env_file: Path | None = None,
) -> Config:
    """Load config.

    Pass `environ` in tests so the real process environment is ignored.
    When `environ` is omitted, the process environment is used and `.env`
    (or `A1_ENV_FILE`) fills in keys that are unset.
    """
    if environ is None:
        env: Mapping[str, str] = os.environ
        if env_file is None:
            custom = env.get("A1_ENV_FILE", "")
            env_file = Path(custom) if custom else Path.cwd() / ".env"
        file_env = parse_env_file(env_file)
    else:
        env = environ
        file_env = parse_env_file(env_file) if env_file is not None else {}

    provider = _lookup("A1_LLM_PROVIDER", file_env, env, "mock").strip().lower()
    if provider not in PROVIDERS:
        known = ", ".join(sorted(PROVIDERS))
        raise SystemExit(f"A1_LLM_PROVIDER must be one of {known}, got {provider!r}")
    preset = PROVIDERS[provider]

    base_url = _lookup("A1_LLM_BASE_URL", file_env, env, "").strip()
    if not base_url:
        base_url = str(preset["base_url"])
    base_url = base_url.rstrip("/")

    model = _lookup("A1_LLM_MODEL", file_env, env, "").strip()
    if not model:
        model = str(preset["default_model"])

    api_key = ""
    for name in preset["key_envs"]:  # type: ignore[union-attr]
        found = _lookup(str(name), file_env, env, "")
        if found:
            api_key = found
            break

    data_dir = _resolve_path(_lookup("A1_DATA_DIR", file_env, env, "data"))
    db_path = _resolve_path(_lookup("A1_DB_PATH", file_env, env, str(data_dir / "agent.db")))
    workspace_root = _resolve_path(
        _lookup("A1_WORKSPACE_ROOT", file_env, env, str(data_dir / "workspaces"))
    )
    keepalive_path = _resolve_path(
        _lookup("A1_KEEPALIVE_PATH", file_env, env, str(data_dir / "keepalive.json"))
    )
    pidfile = _resolve_path(_lookup("A1_PIDFILE", file_env, env, str(data_dir / "worker.pid")))

    keepalive_mb = _require_int(_lookup("A1_KEEPALIVE_MB", file_env, env, str(DEFAULT_KEEPALIVE_MB)), "A1_KEEPALIVE_MB")
    if keepalive_mb < 0:
        raise SystemExit("A1_KEEPALIVE_MB must be >= 0")
    if keepalive_mb > MAX_KEEPALIVE_MB:
        raise SystemExit(f"A1_KEEPALIVE_MB must be <= {MAX_KEEPALIVE_MB} (got {keepalive_mb})")

    sandbox = _lookup("A1_SANDBOX", file_env, env, "subprocess").strip().lower()
    if sandbox not in {"subprocess", "docker"}:
        raise SystemExit("A1_SANDBOX must be 'subprocess' or 'docker'")

    max_steps = _require_int(_lookup("A1_MAX_STEPS", file_env, env, "8"), "A1_MAX_STEPS")
    if max_steps < 1:
        raise SystemExit("A1_MAX_STEPS must be >= 1")

    command_timeout = _require_float(_lookup("A1_COMMAND_TIMEOUT", file_env, env, "60"), "A1_COMMAND_TIMEOUT")
    if command_timeout <= 0:
        raise SystemExit("A1_COMMAND_TIMEOUT must be > 0")

    poll_interval = _require_float(_lookup("A1_POLL_INTERVAL", file_env, env, "2"), "A1_POLL_INTERVAL")
    if poll_interval < 0.05:
        raise SystemExit("A1_POLL_INTERVAL must be >= 0.05")

    keepalive_interval = _require_float(
        _lookup("A1_KEEPALIVE_INTERVAL", file_env, env, "300"), "A1_KEEPALIVE_INTERVAL"
    )
    if keepalive_interval < 0.05:
        raise SystemExit("A1_KEEPALIVE_INTERVAL must be >= 0.05")

    retain_days = _require_int(_lookup("A1_RETAIN_DAYS", file_env, env, "30"), "A1_RETAIN_DAYS")
    if retain_days < 1:
        raise SystemExit("A1_RETAIN_DAYS must be >= 1")

    temperature = _require_float(_lookup("A1_TEMPERATURE", file_env, env, "0.2"), "A1_TEMPERATURE")
    if not 0 <= temperature <= 2:
        raise SystemExit("A1_TEMPERATURE must be between 0 and 2")

    max_tokens = _require_int(_lookup("A1_MAX_TOKENS", file_env, env, "2048"), "A1_MAX_TOKENS")
    if not 1 <= max_tokens <= 8192:
        raise SystemExit("A1_MAX_TOKENS must be between 1 and 8192")

    max_tool_chars = _require_int(_lookup("A1_MAX_TOOL_CHARS", file_env, env, "4000"), "A1_MAX_TOOL_CHARS")
    if max_tool_chars < 200:
        raise SystemExit("A1_MAX_TOOL_CHARS must be >= 200")

    llm_timeout = _require_float(_lookup("A1_LLM_TIMEOUT", file_env, env, "120"), "A1_LLM_TIMEOUT")
    if llm_timeout <= 0:
        raise SystemExit("A1_LLM_TIMEOUT must be > 0")

    recover_attempts = _require_int(
        _lookup("A1_MAX_RECOVER_ATTEMPTS", file_env, env, "3"), "A1_MAX_RECOVER_ATTEMPTS"
    )
    if recover_attempts < 1:
        raise SystemExit("A1_MAX_RECOVER_ATTEMPTS must be >= 1")

    effort = _lookup("A1_GROQ_REASONING_EFFORT", file_env, env, "low").strip().lower()
    if effort not in {"off", "low", "medium", "high"}:
        raise SystemExit("A1_GROQ_REASONING_EFFORT must be off, low, medium, or high")

    return Config(
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        model=model,
        data_dir=data_dir,
        db_path=db_path,
        workspace_root=workspace_root,
        max_steps=max_steps,
        command_timeout=command_timeout,
        poll_interval=poll_interval,
        keepalive_mb=keepalive_mb,
        keepalive_interval=keepalive_interval,
        keepalive_path=keepalive_path,
        sandbox=sandbox,
        docker_image=_lookup("A1_DOCKER_IMAGE", file_env, env, "python:3.12-slim-bookworm"),
        retain_days=retain_days,
        openrouter_referer=_lookup("A1_OPENROUTER_REFERER", file_env, env, "https://localhost"),
        openrouter_title=_lookup("A1_OPENROUTER_TITLE", file_env, env, "a1agent"),
        temperature=temperature,
        max_tokens=max_tokens,
        max_tool_chars=max_tool_chars,
        llm_timeout=llm_timeout,
        pidfile=pidfile,
        max_recover_attempts=recover_attempts,
        groq_reasoning_effort=effort,
    )
