import pytest


@pytest.fixture(autouse=True)
def _isolated_runtime(monkeypatch, tmp_path):
    """Keep tests off the network, off the real data dir, and off a 2.5 GB allocation."""
    data = tmp_path / "data"
    monkeypatch.setenv("A1_LLM_PROVIDER", "mock")
    monkeypatch.setenv("A1_KEEPALIVE_MB", "1")
    monkeypatch.setenv("A1_KEEPALIVE_INTERVAL", "3600")
    monkeypatch.setenv("A1_DATA_DIR", str(data))
    monkeypatch.setenv("A1_DB_PATH", str(data / "agent.db"))
    monkeypatch.setenv("A1_WORKSPACE_ROOT", str(data / "workspaces"))
    monkeypatch.setenv("A1_KEEPALIVE_PATH", str(data / "keepalive.json"))
    monkeypatch.setenv("A1_PIDFILE", str(data / "worker.pid"))
    monkeypatch.setenv("A1_POLL_INTERVAL", "0.05")
    monkeypatch.setenv("A1_ENV_FILE", str(tmp_path / "missing.env"))
    for name in ("A1_LLM_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
