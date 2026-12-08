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


def _first_present(obj: dict[str, Any], keys: tuple[str, ...]) -> tuple[str | None, Any]:
    """Return the first key that is present and not None, and its value.

    Not `a or b or c`: a timestamp of 0 is falsy, so the first request of a trace that starts at t=0
    would be skipped as malformed.
    """
    for k in keys:
        if k in obj and obj[k] is not None:
            return k, obj[k]
    return None, None


def _map(obj: dict[str, Any], index: int) -> dict[str, Any]:
    # `created` is the engine's own field and holds whole seconds. A time that the logger wrote
    # beside it is finer, so it is read first.
    time_name, ts = _first_present(obj, ("arrival_time", "timestamp", "created"))
    if ts is None:
        raise KeyError("no timestamp field")

    usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
    body = obj.get("body") if isinstance(obj.get("body"), dict) else {}
    ids, text, prompt_name = obj.get("prompt_token_ids"), None, None
    if ids is not None:
        prompt_name = "prompt_token_ids"
    for where, source in (("", obj), ("body.", body)):
        if isinstance(source.get("messages"), list):
            _, tools = _first_present(source, ("tools", "functions"))
            text = _flatten_messages(source["messages"], tools)
            prompt_name = prompt_name or f"{where}messages"
            break
    else:
        where, prompt = "", obj.get("prompt")
        if prompt is None:
            where, prompt = "body.", body.get("prompt")
        if isinstance(prompt, list):  # a completion request with the prompt as token ids
            ids = prompt if ids is None else ids
        elif isinstance(prompt, str):
            text = prompt
        elif prompt is not None:
            raise TypeError("a prompt must be text or a list of token ids")
        if prompt is not None:
            prompt_name = prompt_name or f"{where}prompt"

    # The answer's length is what the engine reported. Without it, the limit the request set
    # stands in, and the reader counts how often.
    limit_keys = ("max_tokens", "max_completion_tokens")
    limit_name, limit = _first_present(obj, limit_keys)
    if limit is None:
        limit_name, limit = _first_present(body, limit_keys)
        limit_name = f"body.{limit_name}" if limit_name else None
    out = usage.get("completion_tokens")
    _, rid = _first_present(obj, ("id", "request_id"))
    sid_name, sid = _first_present(obj, ("session_id", "conversation_id"))
    # A user, not a conversation: read only when no line of the log has a session.
    uid_name, uid = _first_present(obj, ("user",))
    if ids == [] and text is not None:
        prompt_name = "messages" if isinstance(obj.get("messages"), list) else (
            "body.messages" if isinstance(body.get("messages"), list) else "prompt")
    used = {"the time": time_name, "the prompt": prompt_name,
            "the answer's length": "usage.completion_tokens" if out is not None else limit_name,
            "the session": sid_name}
    return {
        "arrival_ts": ts,
        "token_ids": ids,
        "prompt_text": text,
        "request_id": rid,
        "session_id": sid,
        "user_id": uid,
        "user_field": uid_name,
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": out,
        "output_limit": limit,
        "model": obj.get("model") if obj.get("model") is not None else body.get("model"),
        "used": {part: name for part, name in used.items() if name},
    }


def read(
    path: str | Path,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    salt: int = 0,
    stats: TraceStats | None = None,
) -> Iterator[NormalizedRequest]:
    return stream_jsonl(path, _map, block_size=block_size, salt=salt, stats=stats)
