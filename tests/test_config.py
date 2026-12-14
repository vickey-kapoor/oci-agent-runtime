from pathlib import Path

import pytest

from a1agent.config import DEFAULT_KEEPALIVE_MB, load_config, parse_env_file

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_hold_about_two_and_a_half_gigabytes():
    config = load_config(environ={})
    assert config.provider == "mock"
    assert config.model == "mock"
    assert config.keepalive_mb == DEFAULT_KEEPALIVE_MB
    assert 2048 <= config.keepalive_mb <= 3072
    assert config.api_key == ""
    assert config.sandbox == "subprocess"


def test_groq_and_openrouter_defaults():
    groq = load_config(environ={"A1_LLM_PROVIDER": "groq", "GROQ_API_KEY": "test-key"})
    assert groq.base_url == "https://api.groq.com/openai/v1"
    assert groq.model == "openai/gpt-oss-20b"
    assert groq.api_key == "test-key"
    assert groq.groq_reasoning_effort == "low"
    assert "test-key" not in groq.for_log().values()

    routed = load_config(environ={"A1_LLM_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "test-key"})
    assert routed.base_url == "https://openrouter.ai/api/v1"
    assert routed.model == "openrouter/free"
    assert routed.api_key == "test-key"


def test_explicit_key_wins_over_provider_key():
    config = load_config(
        environ={
            "A1_LLM_PROVIDER": "groq",
            "A1_LLM_API_KEY": "primary",
            "GROQ_API_KEY": "other",
        }
    )
    assert config.api_key == "primary"


def test_process_env_wins_over_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("A1_LLM_PROVIDER=groq\nA1_KEEPALIVE_MB=2048\n", encoding="utf-8")
    config = load_config(
        environ={"A1_LLM_PROVIDER": "mock", "A1_KEEPALIVE_MB": "32"},
        env_file=env_file,
    )
    assert config.provider == "mock"
    assert config.keepalive_mb == 32


def test_example_env_is_safe_to_boot():
    config = load_config(environ={}, env_file=ROOT / ".env.example")
    assert config.provider == "mock"
    assert config.keepalive_mb == 2560
    assert config.api_key == ""


def test_rejects_unknown_provider_and_huge_buffer():
    with pytest.raises(SystemExit):
        load_config(environ={"A1_LLM_PROVIDER": "somewhere"})
    with pytest.raises(SystemExit):
        load_config(environ={"A1_KEEPALIVE_MB": "99999"})
    with pytest.raises(SystemExit):
        load_config(environ={"A1_KEEPALIVE_MB": "-1"})
    zero = load_config(environ={"A1_KEEPALIVE_MB": "0"})
    assert zero.keepalive_mb == 0


def test_parse_env_file_quotes_and_comments(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "\n# comment\nexport A1_LLM_MODEL=\"quoted model\"\nA1_LLM_PROVIDER=mock\n",
        encoding="utf-8",
    )
    values = parse_env_file(path)
    assert values["A1_LLM_MODEL"] == "quoted model"
    assert values["A1_LLM_PROVIDER"] == "mock"
    assert parse_env_file(tmp_path / "missing") == {}
