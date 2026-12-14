import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET = re.compile(r"(gsk_[A-Za-z0-9]{10,}|sk-or-v1-[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{20,})")
SKIP = {".git", ".venv", "venv", "data", "__pycache__", ".pytest_cache"}


def test_repository_has_no_live_api_keys():
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in SKIP for part in path.parts):
            continue
        if path.suffix in {".pyc", ".db"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert SECRET.search(text) is None, path


def test_image_is_not_pinned_to_amd64():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    instructions = [
        line
        for line in dockerfile.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    from_lines = [line.strip() for line in instructions if line.startswith("FROM")]
    assert from_lines == ["FROM python:3.12-slim-bookworm"]
    assert "--platform" not in "\n".join(instructions)
    assert "platform:" not in compose
    assert "linux/amd64" not in compose
    assert "mem_limit: 8g" in compose
    assert "memswap_limit: 8g" in compose
    assert "A1_KEEPALIVE_MB: ${A1_KEEPALIVE_MB:-2560}" in compose
    assert "a1agent.entrypoint" in dockerfile
