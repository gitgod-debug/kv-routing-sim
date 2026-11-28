"""Shared machinery for JSONL trace adapters.

A malformed line is skipped and counted by reason in `TraceStats`, since real serving logs are
dirty; a malformed configuration fails at startup instead.
"""

from __future__ import annotations

import datetime
import gzip
import json
import math
import statistics
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

from ..hashing import DEFAULT_BLOCK_SIZE, approx_token_ids, chain_hashes, scaled_chain_hashes
from ..schema import LARGEST_SECONDS, NormalizedRequest, TraceStats

# What converting one record's fields can raise. Each skips that record, never the whole file.
RECORD_ERRORS = (ValueError, TypeError, OverflowError, AttributeError, KeyError, IndexError)
# What decoding one line can raise: text that is not JSON, an integer of thousands of digits, or
# nesting so deep that the decoder gives up. Each skips that line.
LINE_ERRORS = (ValueError, RecursionError)
# Seconds since the epoch are above the first of these from 2001 on. In a log that has such times,
# one below the second (1973) is a missing time written as 0, not a request of that year.
EPOCH_FROM = 1e9
NOT_AN_EPOCH_TIME = 1e8
# Stray times: a few records at one edge of the log, far from all the others. One record is stray
# when it is more than a day from the rest, and a group of up to one record in twenty when it is
# more than a year from the rest. In both cases the distance must also be more than a hundred
# times the span of the log's middle. The zero time of another clock, the year 9999 and
# 2038-01-19 are such times. Replayed as they are, they would stretch the trace over years.
STRAY_DAY_S = 86_400.0
STRAY_YEAR_S = 31_557_600.0
STRAY_GAP_FACTOR = 100
STRAY_SHARE = 20
# A log with prompt text and token counts says how many real tokens one stand-in token is. Within
# 2% the stand-ins are taken as they are. The factor has wide limits, only so that it stays a
# number that can be worked with.
TEXT_SCALE_TOLERANCE = 0.02
TEXT_SCALE_RANGE = (1 / 1024, 1024.0)
# No request has this many tokens. A larger count is 1e308 or a number of thirty digits, which a
# log holds where a value went wrong, and it would print as hundreds of digits in a message.
LARGEST_COUNT = 2**40


class RecordMapper(Protocol):
    """Turn one decoded JSON object into the fields an adapter needs, or raise to skip it."""

    def __call__(self, obj: dict[str, Any], index: int) -> dict[str, Any]: ...


def open_maybe_gzip(path: str | Path):
    # utf-8-sig drops a byte-order mark at the start of the file, which would spoil line one.
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8-sig", errors="replace")
    return p.open("r", encoding="utf-8-sig", errors="replace")


def parse_timestamp(value: Any, *, per_second: float = 1.0) -> float | None:
    """Read a timestamp in the trace's own unit, or return None if the value is not one.

    A number or a numeric string is taken as it is. An ISO 8601 string such as
    2026-11-27T10:00:00Z is converted from seconds since the epoch, at `per_second` units per
    second, and one without an offset is read as UTC. NaN, an infinity, a bool and anything else
    give None.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        if "_" in value:  # Python reads "1_0" as 10, and no log means that
            return None
        try:
            ts = float(value)
        except ValueError:
            try:
                when = datetime.datetime.fromisoformat(value.strip())
            except ValueError:
                return None
            if when.tzinfo is None:
                when = when.replace(tzinfo=datetime.UTC)
            ts = when.timestamp() * per_second
    elif isinstance(value, (int, float)):
        try:
            ts = float(value)
        except OverflowError:  # an integer too large for a float
            return None
    else:
        return None
    return ts if math.isfinite(ts) else None


def whole_number(value: Any) -> int:
    """Read a count: an integer, a float without a fraction, or a string of digits.

    Raises ValueError or TypeError for anything else. A bool, 20.7 and "1_0" are refused, where
    `int()` would give 1, 20 and 10, and so is a number too large to count anything.
    """
    if isinstance(value, bool):
        raise TypeError("a boolean is not a count")
    if isinstance(value, int):
        number = value
    elif isinstance(value, float):
        if not value.is_integer():  # also NaN and the infinities
            raise ValueError(f"{value!r} is not a whole number")
        number = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not (text.isascii() and text.lstrip("+-").isdigit()) or len(text) > 20:
            raise ValueError(f"{value!r} is not a whole number")
        number = int(text)
    else:
        raise TypeError(f"a {type(value).__name__} is not a count")
    if abs(number) > LARGEST_COUNT:
        raise ValueError("too large to be a count")
    return number


def unique_id(request_id: str, taken: dict[str, int], stats: TraceStats, *,
              automatic: bool = False) -> str:
    """Return the id, or the id with #2, #3, ... appended if an earlier request already has it.

    Two requests with one id would share one entry in the simulator's books. `taken` holds every
    id given out so far, each with the last suffix tried for it. A rename is counted, unless the
    id is `automatic`: one the reader made up for a line without an id, which says nothing about
    the log.
    """
    if request_id not in taken:
        taken[request_id] = 1
        return request_id
    n = taken[request_id]
    while True:
        n += 1
        renamed = f"{request_id}#{n}"
        if renamed not in taken:
            break
    taken[request_id] = n
    taken[renamed] = 1
    if not automatic:
        stats.renamed_duplicate_ids += 1
    return renamed


def printable(text: str) -> str:
    """The text with anything that cannot be written as UTF-8 spelled out, such as \\ud800.

    Half a surrogate pair in an id would stop the report from being written.
    """
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def usable_count(value: Any) -> int | None:
    """A token count that a log gives beside a prompt, or None if it gives none that can be used.

    Zero, a negative number and "n/a" are not counts of a prompt that is there.
    """
    if value is None:
        return None
    try:
        number = whole_number(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def stray_times(times: list[float]) -> list[int]:
    """Positions of the records whose time is far from all the others (see `STRAY_SHARE`).

    A second burst of traffic some days after the first is not stray: its records are a group,
    and a group must be more than a year away.
    """
    n = len(times)
    if n < 3:
        return []
    order = sorted(range(n), key=times.__getitem__)
    t = [times[k] for k in order]
    edge = max(1, n // STRAY_SHARE)
    middle = t[edge:n - edge]
    span = middle[-1] - middle[0]

    def far(gap: float, records: int) -> bool:
        least = STRAY_DAY_S if records == 1 else STRAY_YEAR_S
        return gap > least and gap > STRAY_GAP_FACTOR * span

    # On each side, the most records (up to `edge`) that one far gap cuts off from the rest.
    low = next((k for k in range(edge, 0, -1) if far(t[k] - t[k - 1], k)), 0)
    high = next((k for k in range(edge, 0, -1) if far(t[n - k] - t[n - k - 1], k)), 0)
    return order[:low] + order[n - high:]


def _read_rows(
    path: str | Path, mapper: RecordMapper, block_size: int, salt: int, text_scale: float,
) -> tuple[list[tuple], TraceStats]:
    """Read every usable record of the file once.

    Returns:
        The rows and what was skipped. A row is (timestamp, request id, whether the id is the
        reader's own, block hashes, prompt tokens, output tokens, session id, facts). The facts
        say what the reader assumed for that record, so that they are counted only for the
        records that are kept: whether the prompt came as text, the token count the log gave
        for it and its stand-in tokens, whether `max_tokens` stood in for the answer's length,
        whether a count disagreed with the token ids, and the names of the fields it was read
        from.
    """
    stats = TraceStats()
    rows = []

    with open_maybe_gzip(path) as fh:
        for index, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except LINE_ERRORS:
                stats.skip("json_decode_error")
                continue
            if not isinstance(obj, dict):
                stats.skip("not_an_object")
                continue
            try:
                fields = mapper(obj, index)
            except RECORD_ERRORS:
                stats.skip("missing_or_bad_fields")
                continue
            ts = parse_timestamp(fields["arrival_ts"])
            if ts is None:
                stats.skip("bad_timestamp")
                continue

            token_ids = fields.get("token_ids")
            # An empty list of ids beside a prompt's text is a missing list, not an empty prompt.
            from_text = token_ids is None or (token_ids == []
                                              and isinstance(fields.get("prompt_text"), str))
            if from_text:
                text = fields.get("prompt_text")
                if text is None:
                    stats.skip("no_prompt_tokens_or_text")
                    continue
                if not isinstance(text, str):  # a list of prompts, or an object: not one prompt
                    stats.skip("invalid_record")
                    continue
                try:
                    token_ids = approx_token_ids(text)
                except ValueError:  # text that cannot be encoded, such as half a surrogate pair
                    stats.skip("invalid_record")
                    continue
            # A missing output length is unknown, not 0 tokens. An explicit 0 stays 0. Where the
            # log has only the request's limit, the limit stands in, and that is counted.
            ot, from_limit = fields.get("output_tokens"), False
            if ot is None:
                ot = fields.get("output_limit")
                from_limit = ot is not None
            if ot is None:
                stats.skip("no_output_length")
                continue
            try:
                # Every id, not only those in full blocks: a None or "n/a" anywhere is a bad record.
                # A string is not a list of ids, though Python would walk its characters.
                if not isinstance(token_ids, (list, tuple)):
                    raise TypeError("token ids must be a list")
                if not all(type(t) is int for t in token_ids):  # plain integers need no reading
                    token_ids = [whole_number(t) for t in token_ids]
                output_tokens = whole_number(ot)
                if from_text:
                    hashes, prompt_tokens = scaled_chain_hashes(token_ids, text_scale, block_size,
                                                                salt)
                else:
                    # The token ids are the prompt. A count beside them that says otherwise would
                    # add tokens no block holds, or name blocks the prompt does not reach.
                    hashes = chain_hashes(token_ids, block_size, salt)
                    prompt_tokens = len(token_ids)
                given = fields.get("request_id")
                automatic = given is None or given == ""
                request_id = f"r{index}" if automatic else printable(str(given))
                # An empty session id is a missing one, not a session that every such line is in.
                sid = fields.get("session_id")
                if sid is None or (isinstance(sid, str) and not sid.strip()):
                    session_id = None
                else:
                    session_id = printable(str(sid))
            except RECORD_ERRORS:
                stats.skip("invalid_record")
                continue
            if output_tokens < 0:
                stats.skip("invalid_record")
                continue
            if prompt_tokens == 0 or not token_ids:
                stats.skip("empty_prompt")
                continue
            # A count that cannot be used is no count. It never costs the record.
            given_count = fields.get("prompt_tokens")
            counted = usable_count(given_count)
            facts = {"text": from_text, "limit": from_limit,
                     "counted": counted if from_text else None,
                     "stand_in": len(token_ids) if from_text else 0,
                     "differs": not from_text and given_count is not None
                     and counted != prompt_tokens,
                     "used": fields.get("used") or {}}
            rows.append((ts, request_id, automatic, hashes, prompt_tokens, output_tokens,
                         session_id, facts))
    return rows, stats


def _text_facts(rows: list[tuple]) -> tuple[list[dict], list[float]]:
    """The facts of the records whose prompt came as text, and each one's own ratio of the
    log's token count to its stand-in tokens, where the log gave a count."""
    text = [row[7] for row in rows if row[7]["text"]]
    ratios = [f["counted"] / f["stand_in"] for f in text if f["counted"] and f["stand_in"]]
    return text, ratios


def stream_jsonl(
    path: str | Path,
    mapper: RecordMapper,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    salt: int = 0,
    stats: TraceStats | None = None,
) -> Iterator[NormalizedRequest]:
    """Read a JSONL trace as `NormalizedRequest`s, in order of arrival.

    The prompt is hashed here and discarded, so nothing downstream sees prompt text or token ids.
    Time starts at the earliest valid timestamp, so the file is read to the end before the first
    request is returned. Requests that arrive together keep the file's order.

    A prompt given as token ids is taken as it is. A prompt given as text is cut into stand-in
    tokens. When the log also has the engine's token counts for such prompts, the file is read a
    second time, with each stand-in token counted as the log's typical ratio of a count to its
    stand-in tokens. The median is used, so that one wrong count does not move every prompt.

    Raises:
        ValueError: the timestamps are too large to be seconds. Read as seconds, a log in
            milliseconds would be replayed a thousand times slower, so it is refused.
    """
    stats = stats if stats is not None else TraceStats()
    rows, found = _read_rows(path, mapper, block_size, salt, 1.0)
    _, ratios = _text_facts(rows)
    typical = statistics.median(ratios) if ratios else 1.0
    scale = 1.0
    if abs(typical - 1.0) > TEXT_SCALE_TOLERANCE:
        scale = min(max(typical, TEXT_SCALE_RANGE[0]), TEXT_SCALE_RANGE[1])
        rows, found = _read_rows(path, mapper, block_size, salt, scale)

    if rows:
        stray = set(stray_times([row[0] for row in rows]))
        if stray:
            rows = [row for k, row in enumerate(rows) if k not in stray]
            for _ in stray:
                found.skip("timestamp_far_from_the_rest")
    if rows:
        if max(row[0] for row in rows) >= EPOCH_FROM:
            kept = [row for row in rows if row[0] >= NOT_AN_EPOCH_TIME]
            for _ in range(len(rows) - len(kept)):
                found.skip("timestamp_far_from_the_rest")
            rows = kept
        largest = max((row[0] for row in rows), key=abs)
        if abs(largest) >= LARGEST_SECONDS:
            raise ValueError(
                f"a timestamp of {largest:,.0f} is too large to be seconds. This format takes "
                "seconds, since the epoch or from any start. If the log has milliseconds, divide "
                "them by 1,000 first")

    stats.skipped_lines += found.skipped_lines
    for reason, n in found.skip_reasons.items():
        stats.skip_reasons[reason] = stats.skip_reasons.get(reason, 0) + n
    # What the reader assumed is counted for the records that are kept, and no others.
    for kind, key in (("max_tokens_as_output_length", "limit"),
                      ("prompt_count_differs_from_token_ids", "differs")):
        n = sum(1 for row in rows if row[7][key])
        if n:
            stats.assumed[kind] = stats.assumed.get(kind, 0) + n
    text, ratios = _text_facts(rows)
    if text:
        counted = [f for f in text if f["counted"] is not None]
        stats.prompt_text = {
            "requests": len(text),
            "requests_with_a_token_count": len(counted),
            "tokens_per_stand_in_token": round(scale, 4),
            "typical_count_per_stand_in_token": round(typical, 4),
            "requests_with_a_count_far_from_it": sum(not scale / 2 <= r <= scale * 2
                                                     for r in ratios),
            "log_prompt_tokens": sum(f["counted"] for f in counted),
            "stand_in_tokens": sum(f["stand_in"] for f in counted),
        }
    names: dict[str, dict[str, int]] = {}
    for row in rows:
        for part, name in row[7]["used"].items():
            names.setdefault(part, {})
            names[part][name] = names[part].get(name, 0) + 1
    for part, by_name in names.items():
        stats.fields_read[part] = sorted(by_name, key=lambda name: (-by_name[name], name))

    # Elapsed time from the earliest request: absolute epochs differ between logs and are not
    # comparable. The sort is stable, so equal times keep the file's order.
    rows.sort(key=lambda row: row[0])
    taken: dict[str, int] = {}
    for ts, request_id, automatic, hashes, prompt_tokens, output_tokens, session_id, _ in rows:
        stats.requests += 1
        yield NormalizedRequest(
            request_id=unique_id(request_id, taken, stats, automatic=automatic),
            arrival_ts=ts - rows[0][0],
            block_hashes=hashes,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            session_id=session_id,
        )
