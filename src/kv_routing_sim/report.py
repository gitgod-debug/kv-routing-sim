"""Render a replay report as Markdown, or as JSON that every parser accepts."""

from __future__ import annotations

import inspect
import json
import math
from dataclasses import dataclass
from typing import Any

from . import __version__
from .traces.adapters import agentx

SLO_MARKS = {True: "yes", False: "no", None: "—"}
"""How the "meets SLO" column reads; the dash means no SLO was defined."""

AGENTX_TOKEN_SCALE = inspect.signature(agentx.read).parameters["token_scale"].default
"""The AgentX reader's default token scale, read from the reader so that the two cannot differ."""


def to_json(payload: Any, *, indent: int | None = None) -> str:
    """Serialize as strict JSON: a NaN or an infinity is written as null.

    Python writes them as NaN and Infinity, which JavaScript's JSON.parse and most other parsers
    reject.
    """
    return json.dumps(_finite(payload), indent=indent, allow_nan=False)


def json_report(report: dict[str, Any], *, indent: int | None = 2) -> str:
    """A report as JSON, with the sentences that qualify its answer and the version that made it.

    The Markdown report prints those sentences next to the recommendation. A program that reads
    the JSON must get them too: an answer for a log that was half skipped is not the same answer.
    """
    notes = [{"text": n.text, "warning": n.warning} for n in recommendation_notes(report)]
    return to_json({"version": __version__, **report, "notes": notes}, indent=indent)


def _finite(node: Any) -> Any:
    if isinstance(node, float):
        return node if math.isfinite(node) else None
    if isinstance(node, dict):
        return {k: _finite(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [_finite(v) for v in node]
    return node


def render_markdown(report: dict[str, Any]) -> str:
    """Render a report, as returned by `ReplayReport.as_dict()`, as Markdown."""
    lines: list[str] = []
    lines += _recommendation_section(report)
    lines += _configurations_section(report)
    lines += _spread_section(report)
    if report.get("trace"):
        lines += ["## Trace", "", "```json", json.dumps(report["trace"], indent=2), "```", ""]
    return "\n".join(lines)


@dataclass(frozen=True)
class Note:
    """A sentence that qualifies the recommendation; a warning calls for caution or action."""

    text: str
    warning: bool = False


def recommendation_notes(report: dict[str, Any]) -> list[Note]:
    """Return the sentences that qualify the recommendation, in display order."""
    rec = report.get("recommendation") or {}
    chosen = rec.get("recommended")
    if not chosen:
        return _trace_notes(report)
    notes = []
    if rec.get("tied_with"):
        tied = ", ".join(rec["tied_with"])
        notes.append(Note(f"tied on replicas with: {tied} (the same fleet costs the same: the "
                          "rupee gap between these only counts how many requests each kept "
                          "within the SLO)"))
    # A cost difference only means something between two configurations that both meet the SLO.
    baseline = rec.get("baseline") or {}
    if (rec.get("inr_delta_pct_vs_baseline") is not None and chosen.get("meets_slo")
            and baseline.get("meets_slo") and baseline.get("policy") != chosen["policy"]):
        delta = rec["replica_delta_vs_baseline"]
        notes.append(Note(f"vs round-robin: {rec['inr_delta_pct_vs_baseline']:+.1f}% cost, "
                          f"{delta:+d} {'replica' if abs(delta) == 1 else 'replicas'}"))
    elif chosen.get("meets_slo") and baseline.get("meets_slo") is False:
        notes.append(Note("round-robin met the SLO on none of the replica counts swept, so there "
                          "is no cost to compare with."))
    spread = report.get("replica_spread") or {}
    firmness = (spread.get("replicas") or {}).get(chosen["policy"])
    if firmness:
        notes.append(Note(_firmness_line(firmness, spread), warning=not firmness["firm"]))
    edge = report.get("edge")
    if edge:
        notes.append(Note(_edge_line(edge), warning=edge["verdict"] in ("knee", "edge")))
    prompts = report.get("prompt_range")
    if prompts and prompts["requests_longer"]:
        share = 100 * prompts["requests_longer"] / prompts["requests"]
        notes.append(Note(
            f"Outside the measured range: {prompts['requests_longer']:,} of "
            f"{prompts['requests']:,} prompts ({share:.0f}%) are longer than "
            f"{prompts['longest_measured']:,} tokens, the longest this profile was timed on (the "
            f"longest here has {prompts['longest_here']:,}). Their timings are extrapolated.",
            warning=True))
    limit = (report.get("targets") or {}).get("tpot_p95_ms")
    points = report.get("points") or []
    if limit is not None and points and all(p.get("p95_tpot_ms") is None for p in points):
        notes.append(Note(
            "Time per output token: no request here has more than one output token, so there is "
            f"no time per token to hold against the {limit:,.0f} ms limit. The fleet is sized on "
            "the first token alone.", warning=True))
    scaling = (report.get("trace") or {}).get("scaling") or {}
    if scaling.get("token_scale", 1) != 1:
        block_size = (report.get("profile") or {}).get("block_size", 16)
        notes.append(Note(_scale_line(scaling, block_size), warning=True))
    return notes + _trace_notes(report)


def _trace_notes(report: dict[str, Any]) -> list[Note]:
    """Say what was read, and what the reader skipped or assumed. The fleet is sized for that.

    A log with many skipped records is replayed at a lower load than it had, an answer length
    taken from `max_tokens` is the longest the answer could be, and a log without session ids has
    no conversations to keep together. Each changes the answer, so each is said next to it and
    not only in the trace's statistics.
    """
    trace = report.get("trace") or {}
    notes = []
    skipped, read = trace.get("skipped_lines") or 0, trace.get("requests") or 0
    traffic = trace.get("traffic")
    if traffic:
        notes.append(Note(_traffic_line(traffic, read)))
        notes += _session_notes(traffic, read)
    if skipped:
        reasons = ", ".join(f"{n:,} {reason}" for reason, n
                            in sorted((trace.get("skip_reasons") or {}).items()))
        notes.append(Note(
            f"Skipped records: {skipped:,} of the log's records were not used ({reasons}). "
            f"This answer is for the {_n(read, 'request')} that {'was' if read == 1 else 'were'} "
            "read, so the log's real load is higher than the load simulated.", warning=True))
    assumed = trace.get("assumed") or {}
    limits = assumed.get("max_tokens_as_output_length")
    if limits:
        notes.append(Note(
            f"Answer lengths: {limits:,} of {read:,} requests had no answer length in the log. "
            "Their `max_tokens` limit was used, which is the longest the answer could be. Real "
            "answers are usually shorter, so the load simulated is too high.", warning=True))
    sessions = assumed.get("repeated_session_id_renamed")
    if sessions:
        notes.append(Note(
            f"Session ids: {sessions:,} sessions had an id that an earlier session already had. "
            "Each was read as a separate session.", warning=True))
    renamed = trace.get("renamed_duplicate_ids") or 0
    if renamed:
        notes.append(Note(
            f"Request ids: {renamed:,} requests had an id that an earlier request already had, "
            "and were renamed. If the log holds the same requests twice, the load simulated is "
            "too high.", warning=True))
    text = trace.get("prompt_text")
    if text:
        notes.append(Note(_prompt_text_line(text, read), warning=True))
    differ = assumed.get("prompt_count_differs_from_token_ids")
    if differ:
        notes.append(Note(
            f"Prompt lengths: {differ:,} requests give a prompt-token count that is not the "
            "number of their token ids. The token ids were used.", warning=True))
    return notes


def _n(count: int, one: str) -> str:
    """1 request, 2 requests."""
    return f"{count:,} {one}" if count == 1 else f"{count:,} {one}s"


def _span(seconds: float) -> str:
    """A length of time in the unit a reader would use for it."""
    for limit, unit, name in ((120, 1, "s"), (7200, 60, "minutes"), (172_800, 3600, "hours"),
                              (2 * 31_557_600, 86_400, "days")):
        if seconds < limit:
            return f"{seconds / unit:.0f} s" if unit == 1 else f"{seconds / unit:,.1f} {name}"
    return f"{seconds / 31_557_600:,.1f} years"


def _rate(per_second: float) -> str:
    """Requests per second, or per minute, hour or day when a second holds too few to read."""
    for unit, name in ((1, "second"), (60, "minute"), (3600, "hour"), (86_400, "day")):
        value = per_second * unit
        if value >= 0.1 or name == "day":
            digits = 0 if value >= 100 else 1 if value >= 1 else 2
            return (f"{value:,.{digits}f} per {name}" if value >= 0.005
                    else f"under 0.01 per {name}")
    raise AssertionError("unreachable")


def _traffic_line(traffic: dict[str, Any], read: int) -> str:
    """What was read, in terms a user can check against the log before trusting the answer."""
    sessions = traffic["sessions"] + traffic["requests_without_session_id"]
    span = traffic["duration_s"]
    over = f" over {_span(span)} ({_rate(read / span)})" if span > 0 else " at one instant"
    return (f"Traffic read: {_n(read, 'request')} in {_n(sessions, 'session')}{over}, with "
            f"{traffic['prompt_tokens']:,} prompt tokens and {traffic['output_tokens']:,} answer "
            "tokens.")


def _session_notes(traffic: dict[str, Any], read: int) -> list[Note]:
    """Warn when the log gives the session-aware policies nothing to work with."""
    without, named = traffic["requests_without_session_id"], traffic["sessions"]
    if without == read:
        return [Note(
            "Sessions: no request in this log has a session id, so each request was read as a "
            "conversation of its own. `session-sticky` then routes like `least-loaded`, and "
            "this answer says nothing about keeping a conversation on one replica.",
            warning=True)]
    if without:
        return [Note(
            f"Sessions: {without:,} of {read:,} requests have no session id. Each of them was "
            "read as a conversation of its own.", warning=True)]
    if named == 1 and read > 1:
        return [Note(
            f"Sessions: all {read:,} requests have the same session id, so the log was read as "
            "one conversation, and `session-sticky` sends all of it to one replica. If that "
            "field names a user or a key and not a conversation, this answer is not for your "
            "traffic.", warning=True)]
    return []


def _prompt_text_line(text: dict[str, Any], read: int) -> str:
    """Say that prompts came as text, and what the log's own token counts did to their lengths."""
    line = (f"Prompt text: {text['requests']:,} of {read:,} requests gave their prompt as text, "
            "not as token ids. The text was cut into stand-in tokens of about four characters, "
            "so block boundaries differ from the engine's and the hit rates are approximate.")
    counted, stand_in = text.get("log_prompt_tokens") or 0, text.get("stand_in_tokens") or 0
    scale = text.get("tokens_per_stand_in_token", 1)
    if counted and stand_in:
        if scale != 1:
            line += (f" The log's own counts give {counted:,} prompt tokens where the text gave "
                     f"{stand_in:,} stand-ins, so each stand-in was counted as {scale:.2f} "
                     "tokens.")
        if not 0.5 <= counted / stand_in <= 2:
            line += (" A tokenizer does not explain a difference that large: check that the log "
                     "holds the whole prompt. Images are in the count and not in the text.")
    return line + " A log with token ids is exact."


def _recommendation_section(report: dict[str, Any]) -> list[str]:
    rec = report.get("recommendation") or {}
    chosen = rec.get("recommended")
    if not chosen:
        return []
    name = chosen["policy"]
    traffic = (report.get("trace") or {}).get("traffic") or {}
    if name == "session-sticky" and traffic and not traffic.get("sessions"):
        # Without session ids this policy has nothing to keep together.
        name += " (here the same as least-loaded: the log has no session ids)"
    lines = [
        "## Recommendation",
        "",
        f"**{name} on {_n(chosen['n_replicas'], 'replica')}** — {rec.get('reason', '')}",
        "",
    ]
    for note in recommendation_notes(report):
        lines += [note.text, ""]
    if rec.get("WARNING"):
        lines += [f"> Warning: {rec['WARNING']}", ""]
    return lines


def _configurations_section(report: dict[str, Any]) -> list[str]:
    points = report.get("points") or []
    if not points:
        return []
    lines = [
        "## All configurations",
        "",
        ("| policy | replicas | hit rate | p50 TTFT ms | p95 TTFT ms | p95 ms per token | "
         "INR/1k | imbalance | meets SLO |"),
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for p in points:
        inr = "—" if p["inr_per_1k_requests"] is None else f"{p['inr_per_1k_requests']:.3f}"
        tpot = "—" if p.get("p95_tpot_ms") is None else f"{p['p95_tpot_ms']:.1f}"
        lines.append(
            f"| {p['policy']} | {p['n_replicas']} | {p['hit_rate']:.4f} | "
            f"{p['p50_ttft_ms']:.1f} | {p['p95_ttft_ms']:.1f} | {tpot} | {inr} | "
            f"{p['load_imbalance']:.3f} | {SLO_MARKS[p['meets_slo']]} |"
        )
    lines.append("")
    if report.get("slo"):
        lines += [report["slo"], ""]
    return lines


def _spread_section(report: dict[str, Any]) -> list[str]:
    spread = report.get("replica_spread")
    if not (spread and spread.get("replicas")):
        note = report.get("replica_spread_note")
        return [f"> Note: {note}", ""] if note else []
    top = spread["swept_up_to"]
    lines = [
        "## How firm are the replica counts?",
        "",
        (f"The calibration measured every timing cell {spread['repeats']} times. The same "
         "sizing, on the fit of each repeat alone:"),
        "",
        "| policy | all repeats together | each repeat alone |",
        "|---|---:|---|",
    ]
    for policy, row in spread["replicas"].items():
        repeats = " · ".join(_count(n, top) for n in row["repeats"])
        lines.append(f"| {policy} | {_count(row['pooled'], top)} | {repeats} |")
    lines += [
        "",
        ("This is how much one calibration's own repeats disagree: a floor on the uncertainty, "
         "not a confidence interval. On a live T4, another calibration run within the hour gave "
         "a count outside a run's own range in 16% of cases, and outside it by more than one "
         "replica in 5%, so size for the top of the range, plus one. The range says nothing "
         "about another day or another software image. Three calibrations of one GPU type all "
         "gave a count at 91 of 144 points: the same one at 62 and within one replica at 86. At 9 "
         "more points they disagreed on whether the target could be held at all."),
        "",
    ]
    return lines


def _count(n: int | None, swept_up_to: int) -> str:
    return f"not met on {swept_up_to}" if n is None else str(n)


def _ratio(scale: float) -> str:
    """0.03125 as 1/32. A scale that is not one over a whole number stays a decimal."""
    k = round(1 / scale)
    return f"1/{k}" if scale < 1 and abs(k * scale - 1) < 1e-9 else f"{scale:g}"


def _scale_line(scaling: dict[str, Any], block_size: int) -> str:
    """Say that the reader scaled every token count, and how to read the trace at another scale."""
    scale = scaling["token_scale"]
    line = f"Token counts were scaled by {_ratio(scale)} when the trace was read"
    if "concurrency" not in scaling:  # Mooncake or Bailian: the scale was asked for
        return f"{line} (--token-scale). Use --token-scale 1 for the trace at its recorded size."
    if scale == AGENTX_TOKEN_SCALE:
        line += ": the AgentX reader's default, so that it fits a T4."
    else:
        line += " (--token-scale)."
    # One 64-token AgentX block must fit in one simulator block, so the scale is at most
    # block_size / 64.
    largest = block_size / 64
    if largest >= 1:
        return f"{line} Use --token-scale 1 for the trace at its recorded size."
    return (f"{line} With {block_size}-token blocks the largest scale is {_ratio(largest)} "
            f"(--token-scale {largest:g}). The trace at its recorded size needs a profile with "
            "64-token blocks.")


def _firmness_line(row: dict[str, Any], spread: dict[str, Any]) -> str:
    """Describe how the recommended policy's replica count varies across calibration repeats."""
    top, repeats = spread["swept_up_to"], spread["repeats"]
    if row["firm"] and row["max"] is None:
        return (f"How firm: the target is not met on up to {top} replicas with any of the "
                f"calibration's {repeats} repeats taken alone either.")
    if row["firm"]:
        return (f"How firm: the same count on each of the calibration's {repeats} repeats taken "
                "alone; still allow one more, because another calibration run can differ by a "
                "replica.")
    if row["max"] is None:
        return (f"How firm: not firm. Across the calibration's {repeats} repeats taken alone, "
                f"the count runs from {row['min']} to more than the {top} replicas swept: on at "
                "least one repeat the target is not met at all. Sweep more replicas before "
                "sizing.")
    return (f"How firm: {row['min']} to {row['max']} replicas across the calibration's {repeats} "
            "repeats taken alone; size for the larger, plus one.")


def _ms(value: float) -> str:
    """Milliseconds with one decimal below 1,000, so 92.8 and 99.7 do not both read as a limit."""
    return f"{value:,.1f}" if abs(value) < 1000 else f"{value:,.0f}"


def _edge_line(edge: dict[str, Any]) -> str:
    """Describe how close to saturation the recommended configuration sits."""
    pct = round((edge["slowdown"] - 1) * 100)

    def moved(label: str, pair: list, factor: float | None) -> str | None:
        if factor is None:
            return None
        return f"{label} {_ms(pair[0])} to {_ms(pair[1])} ms (×{factor:.2f})"

    changes = [m for m in (moved("p95 TTFT", edge["p95_ttft_ms"], edge["ttft_factor"]),
                           moved("p95 time per token", edge["p95_tpot_ms"], edge["tpot_factor"]))
               if m]
    what = "; ".join(changes)
    verdict = edge["verdict"]
    if verdict == "knee":
        knee_pct = round((edge["knee_factor"] - 1) * 100)
        return (f"At the knee: with timings {pct}% slower, {what}. A {pct}% change in the timings "
                f"moves a p95 by more than {knee_pct}%, so the fleet is close to saturation, "
                "where the simulator's latencies were 1.5–1.7× off on a live GPU. Do not trust "
                "this count: size at least one replica higher, and measure.")
    if verdict == "edge":
        return (f"At the edge: with timings {pct}% slower this configuration no longer meets the "
                f"SLO on every seed ({what}; these are means over the seeds). Two calibrations "
                "of the same GPU differ by that much: allow one replica more.")
    if verdict == "not_met":
        return f"With timings {pct}% slower: {what}."
    return f"Not at the edge: with timings {pct}% slower it still meets the SLO ({what})."
