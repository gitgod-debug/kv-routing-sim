"""Adapter for vLLM-style JSONL request logs.

vLLM has no single log format, so each field is read from the first of several names seen in
practice (the alias tuples below). A log with `prompt_token_ids` is preferred, and a `prompt` that
is a list is read as token ids too: vLLM takes a prompt as text or as a list of ids, and a list is
never text. With text alone, `hashing.approx_token_ids` stands in, and its block boundaries will
not match the engine's.

`text` and `token_ids` are not names of the prompt here. In vLLM's and OpenAI's own responses
they hold the answer, and a log that has the prompt under `input` and the answer under `text`
would have been replayed with the answers as its prompts.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..hashing import DEFAULT_BLOCK_SIZE
from ..schema import NormalizedRequest, TraceStats
from .base import stream_jsonl

_TS = ("arrival_time", "timestamp", "arrival_ts", "created", "time", "start_time")
_IDS = ("prompt_token_ids", "input_ids")
_TEXT = ("prompt", "input")
_RID = ("request_id", "id", "req_id")
_SID = ("session_id", "conversation_id", "session")
_UID = ("user_id",)  # a user, not a conversation: read only when no line of the log has a session
_PTOK = ("num_prompt_tokens", "prompt_tokens", "n_prompt_tokens")
_OTOK = ("num_generated_tokens", "output_tokens", "completion_tokens")
_LIMIT = ("max_tokens",)  # the request's limit: it stands in for a missing count, and is counted


def _first(obj: dict[str, Any], keys: tuple[str, ...]) -> tuple[str | None, Any]:
    """The first of `keys` that the record has with a value, and that value."""
    for k in keys:
        if k in obj and obj[k] is not None:
            return k, obj[k]
    return None, None


def _map(obj: dict[str, Any], index: int) -> dict[str, Any]:
    time_name, ts = _first(obj, _TS)
    if ts is None:
        raise KeyError("no timestamp field")
    ids_name, ids = _first(obj, _IDS)
    text_name, text = _first(obj, _TEXT)
    if ids is None and isinstance(text, list):
        # The shared reader checks every entry, so 12.0 is read as 12 and a list of strings (a
        # batch of prompts) skips the record.
        ids_name, ids, text = text_name, text, None
    _, rid = _first(obj, _RID)
    sid_name, sid = _first(obj, _SID)
    uid_name, uid = _first(obj, _UID)
    _, count = _first(obj, _PTOK)
    out_name, out = _first(obj, _OTOK)
    limit_name, limit = _first(obj, _LIMIT)
    # A log line that keeps the engine's whole response has the counts in its `usage` block.
    usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
    if out is None and usage.get("completion_tokens") is not None:
        out_name, out = "usage.completion_tokens", usage["completion_tokens"]
    if count is None:
        count = usage.get("prompt_tokens")
    # An empty list of ids beside a prompt's text is no prompt: the text is read.
    ids_used = ids is not None and not (ids == [] and isinstance(text, str))
    used = {"the time": time_name, "the prompt": ids_name if ids_used else text_name,
            "the answer's length": out_name or limit_name, "the session": sid_name}
    return {
        "arrival_ts": ts,
        "token_ids": ids,
        "prompt_text": text,
        "request_id": rid,
        "session_id": sid,
        "user_id": uid,
        "user_field": uid_name,
        "prompt_tokens": count,
        "output_tokens": out,
        "output_limit": limit,
        "model": obj.get("model"),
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
