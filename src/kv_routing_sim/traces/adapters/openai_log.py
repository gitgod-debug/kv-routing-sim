"""Adapter for OpenAI-style request logs: chat completions with a `usage` block.

The prompt is the tool definitions followed by the `messages` list, flattened in order: a chat
prompt's shared prefix is its tools and its leading system messages, and any other order would
destroy that prefix. Tool definitions and tool calls are part of what the engine tokenizes, so
they are part of the text here. Without them an agent's log would lose most of its shared prefix.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..hashing import DEFAULT_BLOCK_SIZE
from ..schema import NormalizedRequest, TraceStats
from .base import stream_jsonl


def _compact(value: Any) -> str:
    """A tool definition or a tool call as one line of text, the same for the same content."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _flatten_messages(messages: list[dict[str, Any]], tools: Any = None) -> str:
    parts: list[str] = []
    if tools:
        parts.append(f"tools: {_compact(tools)}")
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", ""))
        content = m.get("content", "")
        if isinstance(content, list):  # multimodal / content-parts form
            content = " ".join(
                str(c.get("text", "")) for c in content if isinstance(c, dict)
            )
        if content is None:  # an assistant message that only calls tools
            content = ""
        line = f"{role}: {content}"
        calls = m.get("tool_calls") or m.get("function_call")
        if calls:
            line += f" {_compact(calls)}"
        parts.append(line)
    return "\n".join(parts)


def _first_present(obj: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Return the value of the first key that is present and not None.

    Not `a or b or c`: a timestamp of 0 is falsy, so the first request of a trace that starts at t=0
    would be skipped as malformed.
    """
    for k in keys:
        if k in obj and obj[k] is not None:
            return obj[k]
    return None


def _map(obj: dict[str, Any], index: int) -> dict[str, Any]:
    ts = _first_present(obj, ("created", "timestamp", "arrival_time"))
    if ts is None:
        raise KeyError("no timestamp field")

    usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
    body = obj.get("body") if isinstance(obj.get("body"), dict) else {}
    ids, text = obj.get("prompt_token_ids"), None
    for source in (obj, body):
        if isinstance(source.get("messages"), list):
            tools = _first_present(source, ("tools", "functions"))
            text = _flatten_messages(source["messages"], tools)
            break
    else:
        prompt = _first_present(obj, ("prompt",))
        if prompt is None:
            prompt = _first_present(body, ("prompt",))
        if isinstance(prompt, list):  # a completion request with the prompt as token ids
            ids = prompt if ids is None else ids
        elif isinstance(prompt, str):
            text = prompt
        elif prompt is not None:
            raise TypeError("a prompt must be text or a list of token ids")

    # The answer's length is what the engine reported. Without it, the limit the request set
    # stands in, and the reader counts how often.
    limit = _first_present(obj, ("max_tokens", "max_completion_tokens"))
    if limit is None:
        limit = _first_present(body, ("max_tokens", "max_completion_tokens"))
    return {
        "arrival_ts": ts,
        "token_ids": ids,
        "prompt_text": text,
        "request_id": _first_present(obj, ("id", "request_id")),
        "session_id": _first_present(obj, ("session_id", "conversation_id", "user")),
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": _first_present(usage, ("completion_tokens",)),
        "output_limit": limit,
    }


def read(
    path: str | Path,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    salt: int = 0,
    stats: TraceStats | None = None,
) -> Iterator[NormalizedRequest]:
    return stream_jsonl(path, _map, block_size=block_size, salt=salt, stats=stats)
