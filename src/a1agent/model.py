"""OpenAI-compatible chat client for Groq, OpenRouter, and a local mock.

The HTTP path uses the stdlib so the service stays small on a 12 GB VM.
Tests inject `transport` and never touch the network.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

from a1agent import __version__

logger = logging.getLogger(__name__)

_KNOWN_TOOLS = {"run_command", "write_file", "read_file", "list_dir", "finish"}

Transport = Callable[[dict[str, Any], dict[str, str]], dict[str, Any]]


class ModelError(Exception):
    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str | None = None

    def assistant_message(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.reasoning:
            message["reasoning"] = self.reasoning
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    },
                }
                for call in self.tool_calls
            ]
        return message


class ModelClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        provider: str = "openai",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout: float = 120,
        referer: str = "https://localhost",
        title: str = "a1agent",
        reasoning_effort: str = "off",
        transport: Transport | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        max_retries: int = 3,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.provider = provider
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.referer = referer
        self.title = title
        self.reasoning_effort = reasoning_effort
        self._transport = transport
        self._sleeper = sleeper
        self.max_retries = max_retries

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        use_groq_extras = self.provider == "groq" and self.reasoning_effort != "off"
        try:
            return self._complete(messages, tools, use_groq_extras)
        except ModelError as exc:
            if exc.status != 400:
                raise
            message = str(exc).lower()
            if use_groq_extras and "reasoning" in message:
                logger.warning("model rejected Groq reasoning fields; retrying without them")
                try:
                    return self._complete(messages, tools, False)
                except ModelError as retry_exc:
                    exc = retry_exc
                    message = str(exc).lower()
                    if exc.status != 400:
                        raise
            if tools and "tool" in message:
                logger.warning("model rejected tools; retrying without tool definitions")
                return self._complete(messages, None, False)
            raise

    def _complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        groq_extras: bool,
    ) -> ModelResponse:
        temperature = self.temperature
        # Groq turns temperature 0 into an error-prone edge. Keep it positive.
        if self.provider == "groq" and temperature <= 0:
            temperature = 1e-8
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if groq_extras:
            # `raw` reasoning plus tools is a 400 on Groq. `parsed` keeps reasoning
            # out of the content so tool calls stay easy to read. `low` effort
            # stays inside the free tier's small tokens-per-minute cap.
            payload["reasoning_format"] = "parsed"
            payload["reasoning_effort"] = self.reasoning_effort
        data = self._post_with_retries(payload)
        return parse_response(data)

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"a1agent/{__version__}",
        }
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = self.referer
            headers["X-Title"] = self.title
        return headers

    def _post_with_retries(self, payload: dict[str, Any]) -> dict[str, Any]:
        delay = 1.0
        last: ModelError | None = None
        attempts = self.max_retries + 1
        for attempt in range(attempts):
            try:
                return self._post(payload)
            except ModelError as exc:
                last = exc
                retriable = exc.status in {429, 500, 502, 503, 504}
                if not retriable or attempt == attempts - 1:
                    raise
                wait = delay
                if exc.retry_after is not None:
                    wait = min(max(exc.retry_after, 0.0), 60.0)
                logger.warning("model HTTP %s, retrying in %.1fs", exc.status, wait)
                self._sleeper(wait)
                delay = min(delay * 2, 30.0)
        assert last is not None
        raise last

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = self._headers()
        if self._transport is not None:
            return self._transport(payload, headers)
        return self._post_urllib(payload, headers)

    def _post_urllib(self, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        url = self.base_url + "/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
                status = getattr(response, "status", 200)
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            retry_after = _retry_after(exc.headers.get("Retry-After") if exc.headers else None)
            raise ModelError(_error_message(raw, exc.code), status=exc.code, retry_after=retry_after) from exc
        except urllib.error.URLError as exc:
            raise ModelError(f"request failed: {exc.reason}") from exc
        try:
            data = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ModelError(f"model returned non-JSON (HTTP {status})") from exc
        if isinstance(data, dict) and "error" in data and "choices" not in data:
            err = data["error"]
            text = err.get("message") if isinstance(err, dict) else str(err)
            raise ModelError(text or "model error", status=status)
        if not isinstance(data, dict):
            raise ModelError("model returned a non-object response")
        return data


class MockModel:
    """Local stand-in used to prove the queue and sandbox without an API key.

    The first turn runs `echo a1agent-ok`. The following turn finishes.
    """

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        del tools
        if any(message.get("role") == "tool" for message in messages):
            return ModelResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_finish",
                        name="finish",
                        arguments={"summary": "mock agent finished; sandbox echoed a1agent-ok"},
                    )
                ],
            )
        return ModelResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id="call_echo",
                    name="run_command",
                    arguments={"command": "echo a1agent-ok"},
                )
            ],
        )


def parse_response(data: dict[str, Any]) -> ModelResponse:
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ModelError("model response missing choices[0].message") from exc
    if not isinstance(message, dict):
        raise ModelError("model response message was not an object")
    content = _coerce_content(message.get("content"))
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    if not isinstance(reasoning, str) or not reasoning:
        reasoning = None
    calls: list[ToolCall] = []
    for index, tool_call in enumerate(message.get("tool_calls") or []):
        parsed = _call_from_api(tool_call, index)
        if parsed is not None:
            calls.append(parsed)
    if not calls:
        calls = extract_tool_calls_from_text(content)
    return ModelResponse(content=content, tool_calls=calls, reasoning=reasoning)


def parse_arguments(value: Any) -> dict[str, Any]:
    if value is None or value == "":
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"_raw": value}
        if isinstance(parsed, str):
            try:
                parsed = json.loads(parsed)
            except json.JSONDecodeError:
                return {"_raw": parsed}
        if isinstance(parsed, dict):
            return parsed
        return {"_raw": parsed}
    return {"_raw": value}


def extract_tool_calls_from_text(text: str) -> list[ToolCall]:
    """Pull tool calls out of models that print JSON instead of using tool_calls."""
    if not text or "{" not in text:
        return []
    decoder = json.JSONDecoder()
    found: list[ToolCall] = []
    index = 0
    while True:
        start = text.find("{", index)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        call = _call_from_obj(obj, len(found))
        if call is not None:
            found.append(call)
        index = max(end, start + 1)
    return found


def _call_from_api(tool_call: Any, index: int) -> ToolCall | None:
    if not isinstance(tool_call, dict):
        return None
    function = tool_call.get("function") or {}
    if not isinstance(function, dict):
        return None
    name = function.get("name")
    if not isinstance(name, str) or not name:
        return None
    return ToolCall(
        id=str(tool_call.get("id") or f"call_{index}"),
        name=name,
        arguments=parse_arguments(function.get("arguments")),
    )


def _call_from_obj(obj: Any, index: int) -> ToolCall | None:
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("tool")
    arguments: Any = None
    if name not in _KNOWN_TOOLS:
        function = obj.get("function")
        if isinstance(function, dict) and function.get("name") in _KNOWN_TOOLS:
            name = function.get("name")
            arguments = function.get("arguments")
        else:
            return None
    else:
        if "arguments" in obj:
            arguments = obj.get("arguments")
        elif "args" in obj:
            arguments = obj.get("args")
        else:
            arguments = {
                key: value
                for key, value in obj.items()
                if key not in {"name", "tool", "id"}
            }
    if not isinstance(arguments, dict):
        arguments = parse_arguments(arguments)
    return ToolCall(id=str(obj.get("id") or f"call_text_{index}"), name=str(name), arguments=arguments)


def _coerce_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content)


def _error_message(raw: bytes, status: int) -> str:
    text = raw.decode("utf-8", errors="replace").strip()
    if len(text) > 500:
        text = text[:500] + "..."
    if not text:
        return f"model HTTP {status}"
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return f"model HTTP {status}: {text}"
    if isinstance(data, dict) and "error" in data:
        err = data["error"]
        if isinstance(err, dict) and err.get("message"):
            return f"model HTTP {status}: {err['message']}"
    return f"model HTTP {status}: {text}"


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None
