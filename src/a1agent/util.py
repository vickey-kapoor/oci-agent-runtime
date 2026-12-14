"""Small helpers shared by the store, sandbox, and client."""

from __future__ import annotations

from datetime import datetime, timezone


def utcnow() -> str:
    """UTC timestamp that sorts lexicographically, including microseconds."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def clip(text: str, limit: int) -> str:
    if limit < 1:
        return ""
    if len(text) <= limit:
        return text
    marker = f"\n... truncated {len(text) - limit} chars ...\n"
    keep = limit - len(marker)
    if keep < 2:
        return text[:limit]
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + text[-tail:]
