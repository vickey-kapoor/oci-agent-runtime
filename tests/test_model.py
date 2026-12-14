import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from a1agent.model import (
    MockModel,
    ModelClient,
    ModelError,
    extract_tool_calls_from_text,
    parse_arguments,
    parse_response,
)


def _ok(content="ok", **message):
    body = {"role": "assistant", "content": content}
    body.update(message)
    return {"choices": [{"message": body}]}


def test_mock_echo_then_finish():
    model = MockModel()
    first = model.complete([{"role": "user", "content": "hi"}], tools=[])
    assert first.tool_calls[0].name == "run_command"
    assert first.tool_calls[0].arguments["command"] == "echo a1agent-ok"
    second = model.complete(
        [
            {"role": "user", "content": "hi"},
            first.assistant_message(),
            {"role": "tool", "tool_call_id": "call_echo", "content": "a1agent-ok"},
        ]
    )
    assert second.tool_calls[0].name == "finish"
    assert "a1agent-ok" in second.tool_calls[0].arguments["summary"]


def test_parse_native_tool_call_and_reasoning():
    response = parse_response(
        _ok(
            content='{"name": "finish", "arguments": {"summary": "ignore me"}}',
            reasoning="because",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "list_dir", "arguments": '{"path": "."}'},
                }
            ],
        )
    )
    assert response.tool_calls[0].name == "list_dir"
    assert response.tool_calls[0].arguments == {"path": "."}
    assert response.assistant_message()["reasoning"] == "because"
    assert response.assistant_message()["tool_calls"][0]["function"]["name"] == "list_dir"


def test_parse_text_tool_call_and_double_encoded_arguments():
    text = '```json\n{"name": "finish", "arguments": {"summary": "done"}}\n```'
    response = parse_response(_ok(content=text))
    assert response.tool_calls[0].name == "finish"
    assert response.tool_calls[0].arguments["summary"] == "done"
    loose = extract_tool_calls_from_text('{"name": "finish", "summary": "plain"}')
    assert loose[0].arguments["summary"] == "plain"
    assert parse_arguments('"{\\"summary\\": \\"done\\"}"') == {"summary": "done"}


def test_retries_429_and_honors_retry_after():
    calls = {"n": 0}
    sleeps = []

    def transport(payload, headers):
        del payload, headers
        calls["n"] += 1
        if calls["n"] == 1:
            raise ModelError("slow", status=429, retry_after=0.5)
        return _ok("later")

    client = ModelClient(
        base_url="http://example.test/v1",
        api_key="test-key",
        model="m",
        transport=transport,
        sleeper=sleeps.append,
        max_retries=2,
    )
    assert client.complete([{"role": "user", "content": "hi"}]).content == "later"
    assert calls["n"] == 2
    assert sleeps == [0.5]


def test_does_not_retry_ordinary_400():
    calls = {"n": 0}

    def transport(payload, headers):
        del payload, headers
        calls["n"] += 1
        raise ModelError("model not found", status=400)

    client = ModelClient(
        base_url="http://example.test/v1",
        api_key="test-key",
        model="m",
        transport=transport,
        sleeper=lambda _seconds: pytest.fail("slept"),
        max_retries=3,
    )
    with pytest.raises(ModelError):
        client.complete([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    assert calls["n"] == 1


def test_drops_tools_or_groq_extras_on_400():
    seen = []

    def transport(payload, headers):
        del headers
        seen.append(("tools" in payload, "reasoning_format" in payload))
        if "reasoning_format" in payload:
            raise ModelError("reasoning_format is not supported", status=400)
        if "tools" in payload:
            raise ModelError("tools are not supported on this model", status=400)
        return _ok("plain")

    client = ModelClient(
        base_url="http://example.test/v1",
        api_key="test-key",
        model="openai/gpt-oss-20b",
        provider="groq",
        reasoning_effort="low",
        temperature=0,
        transport=transport,
        max_retries=0,
    )
    response = client.complete([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    assert response.content == "plain"
    assert seen[0] == (True, True)
    assert seen[-1] == (False, False)


def test_provider_headers_and_groq_payload():
    captured = {}

    def transport(payload, headers):
        captured["payload"] = payload
        captured["headers"] = headers
        return _ok("ok")

    groq = ModelClient(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        model="openai/gpt-oss-20b",
        provider="groq",
        reasoning_effort="low",
        transport=transport,
        max_retries=0,
    )
    groq.complete([{"role": "user", "content": "hi"}])
    assert captured["payload"]["reasoning_format"] == "parsed"
    assert captured["payload"]["reasoning_effort"] == "low"
    assert captured["payload"]["temperature"] == 0.2
    assert "HTTP-Referer" not in captured["headers"]

    openrouter = ModelClient(
        base_url="https://openrouter.ai/api/v1",
        api_key="test-key",
        model="openrouter/free",
        provider="openrouter",
        referer="https://example.test",
        title="a1agent",
        transport=transport,
        max_retries=0,
    )
    openrouter.complete([{"role": "user", "content": "hi"}])
    assert "reasoning_format" not in captured["payload"]
    assert captured["headers"]["HTTP-Referer"] == "https://example.test"
    assert captured["headers"]["X-Title"] == "a1agent"
    assert captured["headers"]["Authorization"] == "Bearer test-key"


def test_urllib_chat_completion_roundtrip():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            seen["body"] = json.loads(self.rfile.read(length))
            seen["auth"] = self.headers.get("Authorization")
            seen["path"] = self.path
            payload = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "finish",
                                            "arguments": '{"summary": "hi"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        client = ModelClient(
            base_url=f"http://{host}:{port}/v1",
            api_key="test-key",
            model="m",
            provider="openai",
            max_retries=0,
        )
        response = client.complete([{"role": "user", "content": "hi"}], tools=[{"type": "function", "function": {"name": "finish"}}])
    finally:
        server.shutdown()
        server.server_close()
    assert response.tool_calls[0].arguments["summary"] == "hi"
    assert seen["auth"] == "Bearer test-key"
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["model"] == "m"
    assert seen["body"]["tools"][0]["function"]["name"] == "finish"
