"""The normalized request record that every adapter emits, and the stats an adapter reports.

`NormalizedRequest` is a slotted frozen dataclass rather than a pydantic model because a sweep may
construct millions of them: about 160 bytes per instance against about 1.2 KB, which at a million
requests is the difference between roughly 150 MiB and 1.1 GiB.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Bump when a field is added, removed or reinterpreted. Every results file records the version it
# was produced under, so two curves are only ever compared when they are actually comparable.
SCHEMA_VERSION = 1

# Seconds since the epoch stay below this until the year 5138. A larger time is in milliseconds
# or finer, or is not a time. The readers refuse it, and the generator does not write it.
LARGEST_SECONDS = 1e11


@dataclass(slots=True, frozen=True)
class NormalizedRequest:
    """One request, as every adapter must produce it.

    The prompt is carried only as a chain of block hashes, with no token ids or text, so a trace
    can be replayed without its prompt text entering the simulator or any output.
    """

    request_id: str
    arrival_ts: float  # seconds from the start of the trace, monotonically non-decreasing
    block_hashes: tuple[int, ...]  # full blocks only; a trailing partial block is never shareable
    prompt_tokens: int
    output_tokens: int
    session_id: str | None = None

    def __post_init__(self) -> None:
        if self.arrival_ts < 0:
            raise ValueError(f"arrival_ts must be >= 0, got {self.arrival_ts}")
        if self.prompt_tokens < 0 or self.output_tokens < 0:
            raise ValueError("token counts must be >= 0")


@dataclass(slots=True)
class TraceStats:
    """What an adapter saw while reading, recorded in the results header.

    Skipped lines are counted by reason, so a results file says how much of its input was dropped.
    """

    schema_version: int = SCHEMA_VERSION
    requests: int = 0
    skipped_lines: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    # Requests whose id an earlier request of the file already had. Each got #2, #3, ... appended.
    renamed_duplicate_ids: int = 0
    # How the reader changed the trace, when it did: the factor on every token count and, for a
    # replay of separately recorded sessions, how many run at once and how their starts are spread.
    scaling: dict[str, float] | None = None
    # What the reader had to assume, counted by kind: an answer length taken from the request's
    # `max_tokens` limit, a session id that repeated and was renamed, or a token count that
    # disagreed with the token ids beside it.
    assumed: dict[str, int] = field(default_factory=dict)
    # For a log that gave prompts as text: how many, and how many real tokens one stand-in token
    # was counted as, from the log's own token counts.
    prompt_text: dict[str, float] | None = None
    # For a log read by field names: which of the log's own names each part was read from, most
    # used first. It is for the report, and is not written into a results header.
    fields_read: dict[str, list[str]] = field(default_factory=dict)
    # For a log read by field names: what only the whole prompt can tell, counted by the reader
    # because a request keeps the hashes of its full blocks and nothing of the rest. It is for
    # the report, and is not written into a results header.
    content_facts: dict[str, int] | None = None

    def skip(self, reason: str) -> None:
        self.skipped_lines += 1
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1

    def assume(self, kind: str) -> None:
        self.assumed[kind] = self.assumed.get(kind, 0) + 1

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "schema_version": self.schema_version,
            "requests": self.requests,
            "skipped_lines": self.skipped_lines,
            "skip_reasons": dict(self.skip_reasons),
            "renamed_duplicate_ids": self.renamed_duplicate_ids,
        }
        if self.scaling is not None:
            out["scaling"] = dict(self.scaling)
        if self.assumed:
            out["assumed"] = dict(self.assumed)
        if self.prompt_text is not None:
            out["prompt_text"] = dict(self.prompt_text)
        return out
