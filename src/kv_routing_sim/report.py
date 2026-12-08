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

ZERO_ANSWER_SHARE = 0.01
"""The report says so when this share of the requests or more has an answer of 0 tokens."""

SHARED_TIME_SHARE = 0.1
"""The report says so when this share of the requests has an arrival time that another has too.

A clock in whole seconds does this from about one request in ten seconds upward. A clock in
milliseconds needs about a hundred requests a second.
"""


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
    """Return the sentences that qualify the recommendation, in display order.

    What was read comes first: a reader should check it before the answer.
    """
    rec = report.get("recommendation") or {}
    chosen = rec.get("recommended")
    if not chosen:
        return _read_notes(report) + _trace_warnings(report)
    notes = _read_notes(report)
    gpus = (report.get("targets") or {}).get("gpus_per_instance") or 1
    if gpus > 1:
        count = chosen["n_replicas"]
        whole = _n(-(-count // gpus), "instance")
        notes.append(Note(f"Instances: {_n(count, 'replica')} "
                          f"{'needs' if count == 1 else 'need'} {whole} of {gpus} GPUs each, "
                          "and an instance is paid for whole."))
    if rec.get("tied_with"):
        tied = ", ".join(rec["tied_with"])
        if gpus > 1:
            notes.append(Note(f"tied on instances with: {tied} (they meet the SLO on the same "
                              "number of instances, so the bill is the same)"))
        else:
            notes.append(Note(f"tied on replicas with: {tied} (the same fleet costs the same per "
                              "hour: the small rupee gap between these comes from each run, how "
                              "many requests met the SLO and how long the run took to finish)"))
    # A cost difference only means something between two configurations that both meet the SLO.
    baseline = rec.get("baseline") or {}
    if (rec.get("inr_delta_pct_vs_baseline") is not None and chosen.get("meets_slo")
            and baseline.get("meets_slo") and baseline.get("policy") != chosen["policy"]):
        # Against a baseline on the same fleet the tie sentence has said it: the same bill.
        if baseline.get("policy") not in (rec.get("tied_with") or ()):
            delta = rec["replica_delta_vs_baseline"]
            notes.append(Note(
                f"vs round-robin: {rec['inr_delta_pct_vs_baseline']:+.1f}% cost, "
                f"{delta:+d} {'replica' if abs(delta) == 1 else 'replicas'}"))
    elif chosen.get("meets_slo") and baseline.get("meets_slo") is False:
        notes.append(Note("round-robin met the SLO on none of the replica counts swept, so there "
                          "is no cost to compare with."))
    cheaper = _cheaper_on_a_larger_fleet(report, chosen, gpus)
    if cheaper:
        notes.append(cheaper)
    gaps = _replica_gaps(report, chosen)
    if gaps:
        notes.append(gaps)
    spread = report.get("replica_spread") or {}
    firmness = (spread.get("replicas") or {}).get(chosen["policy"])
    if firmness:
        notes.append(Note(_firmness_line(firmness, spread), warning=not firmness["firm"]))
    edge = report.get("edge")
    if edge:
        notes.append(Note(_edge_line(edge), warning=edge["verdict"] in ("knee", "edge")))
    short = _target_long_for_the_log(report)
    if short:
        notes.append(short)
    prompts = report.get("prompt_range")
    if prompts:
        line = _measured_range_line(prompts)
        if line:
            notes.append(Note(line, warning=True))
    limit = (report.get("targets") or {}).get("tpot_p95_ms")
    points = report.get("points") or []
    if limit is not None and points and all(p.get("p95_tpot_ms") is None for p in points):
        notes.append(Note(
            "Time per output token: no request here has more than one output token, so there is "
            f"no time per token to hold against the {limit:,.10g} ms limit. The fleet is sized "
            "on the first token alone.", warning=True))
    notes += _trace_warnings(report)
    profile = report.get("profile") or {}
    if "max_num_seqs" in (profile.get("assumed") or ()):
        notes.append(Note(
            f"Profile: its limit on requests in one batch ({profile.get('max_num_seqs'):,}) was "
            "not read from the engine. `kvsim calibrate` assumed it, because vLLM does not "
            "serve that value. If the engine's limit is lower, a replica here takes more "
            "requests at once than the real one.", warning=True))
    if rec.get("WARNING"):
        # A profile that is a guess, or that failed its check: the last word, in every output.
        notes.append(Note(rec["WARNING"], warning=True))
    return notes


def _measured_range_line(prompts: dict[str, Any]) -> str | None:
    """Say how many prompts, and how many contexts with their answers, are longer than the
    profile was timed on."""
    longer, total = prompts["requests_longer"], prompts["requests"]
    grown = prompts.get("requests_longer_with_answer") or 0
    measured = prompts["longest_measured"]
    line = None
    if longer:
        line = (f"Outside the measured range: {longer:,} of {total:,} prompts "
                f"({100 * longer / total:.0f}%) are longer than {measured:,} tokens, the longest "
                f"this profile was timed on (the longest here has {prompts['longest_here']:,}). "
                "Their timings are extrapolated.")
    if grown > longer and line:
        line += (f" With their answers, {grown:,} of {total:,} requests reach a context longer "
                 "than that while they generate, so their time per output token is extrapolated "
                 "too.")
    elif grown > longer:
        line = (f"Outside the measured range: with their answers, {grown:,} of {total:,} "
                f"requests ({100 * grown / total:.0f}%) reach a context longer than "
                f"{measured:,} tokens while they generate, the longest this profile was timed "
                "on. Their time per output token is extrapolated.")
    return line


def _replica_gaps(report: dict[str, Any], chosen: dict[str, Any]) -> Note | None:
    """Say when replica counts below the pick were not run: one of them may meet the SLO too."""
    n = chosen["n_replicas"]
    ran = sorted({p["n_replicas"] for p in report.get("points") or []})
    below = [c for c in ran if c < n]
    if not chosen.get("meets_slo") or n <= 1 or (below and below[-1] == n - 1):
        return None
    start = below[-1] + 1 if below else 1
    return Note(
        f"Replica counts: {start if start == n - 1 else f'{start} to {n - 1}'} "
        f"{'was' if start == n - 1 else 'were'} not run, so a fleet smaller than {n} may meet "
        f"the SLO too. Run --replicas {start}-{n} to know.", warning=True)


def _cheaper_on_a_larger_fleet(report: dict[str, Any], chosen: dict[str, Any],
                               gpus: int) -> Note | None:
    """Say when a larger fleet shows fewer rupees per 1,000 requests than the pick.

    The rupees count only the requests that met the SLO. Of two fleets that both meet it, the
    larger one keeps a few more requests within it, and on fleets of ten replicas or more that
    can outweigh its price. The pick is the smaller fleet, and the table would seem to say
    otherwise without this sentence.
    """
    mine = chosen.get("inr_per_1k_requests")
    if not chosen.get("meets_slo") or mine is None:
        return None

    def fleet(point: dict[str, Any]) -> int:
        return -(-point["n_replicas"] // gpus)

    lower = [p for p in report.get("points") or []
             if p.get("meets_slo") and p.get("inr_per_1k_requests") is not None
             and p["inr_per_1k_requests"] < mine and fleet(p) > fleet(chosen)]
    if not lower:
        return None
    best = min(lower, key=lambda p: (p["inr_per_1k_requests"], p["n_replicas"]))
    return Note(
        f"Rupees: {best['policy']} on {_n(best['n_replicas'], 'replica')} shows fewer rupees "
        f"per 1,000 requests ({best['inr_per_1k_requests']:.3f} against {mine:.3f}), because "
        "it keeps more requests within the SLO. It is the larger fleet, so its bill for the "
        "same hours is higher. The pick is the smallest fleet that meets the SLO.")


TARGET_SHARE_OF_LOG = 0.1
"""The report says so when the first-token target is longer than this share of the log's span.

A fleet that serves fewer requests than arrive builds a queue, and the wait grows with the length
of the log. With a wait allowed of a tenth of the log, a fleet about a tenth too small can pass.
"""


def _target_long_for_the_log(report: dict[str, Any]) -> Note | None:
    """Say when the log is too short to show that a fleet is too small for its traffic."""
    limit = (report.get("targets") or {}).get("ttft_p95_ms")
    traffic = (report.get("trace") or {}).get("traffic") or {}
    span = traffic.get("duration_s")
    if limit is None or span is None or limit / 1000 <= TARGET_SHARE_OF_LOG * span:
        return None
    return Note(
        f"Latency target: the first-token target ({_span(limit / 1000)}) is long against the "
        f"log ({_span(span)}). A fleet that serves fewer requests than arrive builds a queue, "
        "and on a log this short the queue stays under such a target. So a fleet that is too "
        "small for this traffic can meet the SLO here. Use a longer log, or a shorter target.",
        warning=True)


def _read_notes(report: dict[str, Any]) -> list[Note]:
    """What was read, and from which of the log's fields: the first thing to check."""
    trace = report.get("trace") or {}
    notes = []
    if trace.get("traffic"):
        notes.append(Note(_traffic_line(trace["traffic"], trace.get("requests") or 0)))
    fields = trace.get("fields_read")
    if fields:
        parts = [f"{part} from {' or '.join(f'`{name}`' for name in names)}"
                 for part, names in fields.items()]
        notes.append(Note(f"Fields read: {', '.join(parts)}."))
    return notes


def _trace_warnings(report: dict[str, Any]) -> list[Note]:
    """Say what the reader skipped or assumed. The fleet is sized for what was read.

    A log with many skipped records is replayed at a lower load than it had, an answer length
    taken from `max_tokens` is the longest the answer could be, and a log without session ids has
    no conversations to keep together. Each changes the answer, so each is said next to it and
    not only in the trace's statistics.
    """
    trace = report.get("trace") or {}
    notes = []
    skipped, read = trace.get("skipped_lines") or 0, trace.get("requests") or 0
    traffic = trace.get("traffic") or {}
    scaling = trace.get("scaling") or {}
    if scaling.get("token_scale", 1) != 1:
        block_size = (report.get("profile") or {}).get("block_size", 16)
        notes.append(Note(_scale_line(scaling, block_size), warning=True))
    if "concurrency" in scaling:
        notes.append(Note(
            "Arrival times: an AgentX file holds each session on a clock of its own. The reader "
            f"plays {scaling['concurrency']:g} sessions at a time and spreads their starts over "
            f"{scaling.get('stagger_s', 0):g} s. The load simulated comes from that choice, "
            "not from the file.", warning=True))
    if traffic:
        notes += _session_notes(traffic, read)
    session_field = ((trace.get("fields_read") or {}).get("the session") or [None])[0]
    if session_field in ("user", "user_id") and traffic.get("sessions"):
        notes.append(Note(
            f"Sessions: the session id was read from `{session_field}`. That field names a "
            "user, and one user can hold several conversations. `session-sticky` here keeps a "
            "user's requests on one replica, not a conversation's.", warning=True))
    if skipped:
        reasons = ", ".join(f"{n:,} {reason}" for reason, n
                            in sorted((trace.get("skip_reasons") or {}).items()))
        notes.append(Note(
            f"Skipped records: {skipped:,} of the log's records "
            f"{'was' if skipped == 1 else 'were'} not used ({reasons}). "
            f"This answer is for the {_n(read, 'request')} that {'was' if read == 1 else 'were'} "
            "read. If those records were requests, the log's real load is higher than the load "
            "simulated.", warning=True))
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
    same, renamed = traffic.get("same_as_an_earlier_request") or 0, \
        trace.get("renamed_duplicate_ids") or 0
    if same:
        notes.append(Note(
            f"Repeated requests: {_n(same, 'request')} {'is' if same == 1 else 'are'} the same "
            "as an earlier one in session, prompt and answer length, within a second of it. If "
            "the log holds the same requests twice, the load simulated is too high.",
            warning=True))
    if renamed > same:
        # A repeated request repeats its id too. Ids beyond those are on requests that differ.
        other = renamed - same
        notes.append(Note(
            f"Request ids: {_n(other, 'request')} had an id that an earlier, different request "
            f"already had, and {'was' if other == 1 else 'were'} renamed."
            if same else
            f"Request ids: {_n(renamed, 'request')} had an id that an earlier request already "
            f"had, and {'was' if renamed == 1 else 'were'} renamed. If the log holds the same "
            "requests twice, the load simulated is too high.", warning=True))
    models = assumed.get("models_kept_apart")
    if models:
        notes.append(Note(
            f"Models: the log names {models:,} models. Their prompts were kept apart in the "
            "cache, as an engine keeps the prompts of different adapters apart: what one model "
            "has cached is new to another. If these are separate models and not adapters of "
            "one, each has a fleet of its own, and this answer mixes them. Split the log by "
            "model.", warning=True))
    shared = traffic.get("at_a_shared_arrival_time") or 0
    # An AgentX file's arrival times are the reader's own, and the sentence above says so.
    if shared >= max(2, SHARED_TIME_SHARE * read) and "concurrency" not in scaling:
        clock = " (the log's times are whole seconds)" \
            if traffic.get("times_in_whole_seconds") else ""
        notes.append(Note(
            f"Arrival times: {shared:,} of {read:,} requests have the same arrival time as "
            f"another request{clock}. Requests with one time are replayed at the same instant, "
            "in the file's order. The real requests were spread out, so the waiting simulated "
            "can be longer than it was, and hit rates depend on the file's order. A log with "
            "finer times gives a better answer.", warning=True))
    zero = traffic.get("answers_of_zero_tokens") or 0
    if zero and zero >= ZERO_ANSWER_SHARE * read:
        notes.append(Note(
            f"Answer lengths: {zero:,} of {read:,} requests have an answer of 0 tokens in the "
            "log. If the log writes 0 where it did not record the length, as some proxies do for "
            "streamed answers, the load simulated is too low.", warning=True))
    text = trace.get("prompt_text")
    if text:
        notes.append(Note(_prompt_text_line(text, read), warning=True))
    differ = assumed.get("prompt_count_differs_from_token_ids")
    if differ:
        notes.append(Note(
            f"Prompt lengths: {_n(differ, 'request')} {'gives' if differ == 1 else 'give'} a "
            "prompt-token count that is not the number of "
            f"{'its' if differ == 1 else 'their'} token ids. The token ids were used.",
            warning=True))
    if (traffic.get("largest_session") or 0) > 1:
        notes.append(Note(
            "Answers: the cache model holds the blocks of each answer, as vLLM does, but a log "
            "gives the answer's length, not its tokens. So a follow-up that repeats an answer "
            "cannot match those blocks here, while a real engine can. For conversations the hit "
            "rates here are on the low side, most of all for a policy that keeps a session on "
            "one replica."))
    return notes


def _n(count: int, one: str) -> str:
    """1 request, 2 requests."""
    return f"{count:,} {one}" if count == 1 else f"{count:,} {one}s"


def _span(seconds: float) -> str:
    """A length of time in the unit a reader would use for it."""
    # Seconds up to ten minutes: "4.0 minutes" for 243 s and a rate from 243 s do not divide.
    for limit, unit, name in ((600, 1, "s"), (7200, 60, "minutes"), (172_800, 3600, "hours"),
                              (2 * 31_557_600, 86_400, "days")):
        if seconds < limit:
            if unit != 1:
                return f"{seconds / unit:,.1f} {name}"
            # Under ten seconds a whole number hides too much: 0.4 s is not "0 s".
            return (f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.1f} s"
                    if seconds < 10 else f"{seconds:.0f} s")
    years = seconds / 31_557_600
    return f"{years:,.1f} years" if years < 1e6 else f"{years:.1e} years"


def _rate(per_second: float) -> str:
    """Requests per second, or per minute, hour or day when a second holds too few to read."""
    for unit, name in ((1, "second"), (60, "minute"), (3600, "hour"), (86_400, "day")):
        value = per_second * unit
        if value >= 0.1 or name == "day":
            digits = 0 if value >= 100 else 1 if value >= 1 else 2
            return (f"{value:,.{digits}f} requests per {name}" if value >= 0.005
                    else f"under 0.01 requests per {name}")
    raise AssertionError("unreachable")


def _traffic_line(traffic: dict[str, Any], read: int) -> str:
    """What was read, in terms a user can check against the log before trusting the answer."""
    sessions = traffic["sessions"] + traffic["requests_without_session_id"]
    span = traffic["duration_s"]
    over = f" over {_span(span)} ({_rate(read / span)})" if span > 0 else " at one instant"
    return (f"Traffic read: {_n(read, 'request')} in {_n(sessions, 'session')}{over}, with "
            f"{traffic['prompt_tokens']:,} prompt tokens and {traffic['output_tokens']:,} answer "
            "tokens.")


def _no_second_request(traffic: dict[str, Any]) -> bool:
    """Whether no session of the log has a second request, so there is nothing to keep together."""
    return traffic.get("largest_session", 2) <= 1


def _session_notes(traffic: dict[str, Any], read: int) -> list[Note]:
    """Warn when the log gives the session-aware policies nothing to work with, or a guess."""
    without, named = traffic["requests_without_session_id"], traffic["sessions"]
    if traffic.get("sessions_inferred"):
        return [Note(
            "Sessions: this trace format has no session ids. The reader works the sessions out "
            "from which requests continue an earlier prompt, by a rule fitted to the public "
            "Mooncake trace. On a small file, or on a file of another kind, they can be wrong, "
            "and `session-sticky` then keeps together requests that do not belong together.",
            warning=True)]
    if without == read:
        return [Note(
            "Sessions: no request in this log has a session id, so each request was read as a "
            "conversation of its own. `session-sticky` then routes like `least-loaded`, and "
            "this answer says nothing about keeping a conversation on one replica.",
            warning=True)]
    if without:
        return [Note(
            f"Sessions: {without:,} of {read:,} requests have no session id. Each of them was "
            "read as a conversation of its own.", warning=True), *_one_large_session(traffic,
                                                                                     read)]
    if named == 1 and read > 1:
        return [Note(
            f"Sessions: all {read:,} requests have the same session id, so the log was read as "
            "one conversation, and `session-sticky` sends all of it to one replica. If that "
            "field names a user or a key and not a conversation, this answer is not for your "
            "traffic.", warning=True)]
    if _no_second_request(traffic) and read > 1:
        return [Note(
            f"Sessions: each of the {read:,} requests has a session id of its own, so no "
            "conversation here has a second request. `session-sticky` then routes like "
            "`least-loaded`. If that field is a request id and not a conversation, this answer "
            "says nothing about keeping a conversation on one replica.", warning=True)]
    return _one_large_session(traffic, read)


def _one_large_session(traffic: dict[str, Any], read: int) -> list[Note]:
    """Warn when one session id holds a tenth of the log and ten times a typical session.

    A log that writes a word such as "anonymous" or "default" where it has no session gives
    such a session, and `session-sticky` then sends all of it to one replica.
    """
    largest, typical = traffic.get("largest_session") or 0, traffic.get("median_session") or 0
    if not (traffic.get("sessions", 0) > 1 and largest >= SESSION_SHARE * read
            and largest >= SESSION_FACTOR * max(typical, 1)):
        return []
    return [Note(
        f"Sessions: the session id `{traffic.get('largest_session_id')}` has {largest:,} of the "
        f"{read:,} requests, where a typical session has {typical:g}. If it stands for no "
        "session, as a placeholder such as `anonymous` does, those requests are not one "
        "conversation, and `session-sticky` sends all of them to one replica.", warning=True)]


SESSION_SHARE = 0.1
SESSION_FACTOR = 10
"""One session this large against the log and against a typical session is said."""


TEXT_KINDS_APART = 1.5
"""A log holds several kinds of text when the requests' own ratios lie this far apart."""
TEXT_TOTAL_OFF = 0.05
"""The report says so when the prompts as read miss the log's own total by more than this."""
OTHER_SCRIPT_SHARE = 0.2
"""Text is taken to be in a script without spaces from this share of non-ASCII characters."""


def _prompt_text_line(text: dict[str, Any], read: int) -> str:
    """Say that prompts came as text, and what the log's own token counts did to their lengths."""
    line = (f"Prompt text: {text['requests']:,} of {read:,} requests gave their prompt as text, "
            "not as token ids. The text was cut into stand-in tokens of about four characters, "
            "so block boundaries differ from the engine's and the hit rates are approximate.")
    scale = text.get("tokens_per_stand_in_token", 1)
    typical = text.get("typical_count_per_stand_in_token", scale)
    characters = text.get("characters") or 0
    other_script = (characters > 0 and (text.get("characters_outside_ascii") or 0)
                    >= OTHER_SCRIPT_SHARE * characters)
    counted = text.get("requests_with_a_token_count") or 0
    if counted:
        got, said = text.get("prompt_tokens_read"), text.get("log_prompt_tokens")
        adds_up = bool(got and said and abs(got - said) <= TEXT_TOTAL_OFF * said)
        if scale != 1:
            line += (f" The log's own token counts are {scale:.2f} times the stand-ins, so each "
                     f"stand-in was counted as {scale:.2f} tokens"
                     + (" and the prompt lengths add up to the log's own total." if adds_up
                        else "."))
        low, high = text.get("count_per_stand_in_low"), text.get("count_per_stand_in_high")
        if low and high and high / low > TEXT_KINDS_APART:
            line += (f" The counts of single requests lie between {low:.2f} and {high:.2f} "
                     "times their stand-ins, so the log holds kinds of text that a tokenizer "
                     "cuts differently. One factor fits them in total only: a single prompt is "
                     f"up to {100 * (scale / low - 1):.0f}% too long or "
                     f"{100 * (1 - scale / high):.0f}% too short here. Each kind replayed as a "
                     "log of its own gets its own factor.")
        far = text.get("requests_with_a_count_far_from_it") or 0
        if far:
            line += (f" {_n(far, 'request')} {'has' if far == 1 else 'have'} a count that is "
                     "more than four times or less than a quarter of what the others give for "
                     "such a text. Their counts were not used for the factor.")
        if got and said and not adds_up:
            line += (f" As read, the prompts with a count add up to {got:,} tokens, and the "
                     f"log's counts to {said:,}: the load simulated is "
                     f"{100 * abs(got - said) / said:.0f}% too "
                     f"{'low' if got < said else 'high'}.")
        if not 0.4 <= typical <= 2.5:
            line += (" Text in a script without spaces, such as Chinese, has far more tokens "
                     "than one for four characters, which explains a ratio like this."
                     if other_script and typical > 2.5 else
                     " A ratio like this is unusual for text: check that the log holds the "
                     "whole prompt. Images are in the count and not in the text.")
    if other_script and counted < text["requests"]:
        share = 100 * text["characters_outside_ascii"] / characters
        line += (f" {share:.0f}% of the text's characters are outside ASCII. Four characters "
                 "to a token is a rule for English. A script without spaces, such as Chinese, "
                 "has far more tokens, so the prompts without a token count are too short here "
                 "and the load simulated is too low. The engine's token counts "
                 "(`usage.prompt_tokens`) or token ids correct this.")
    return line + " With token ids the prompts are read exactly."


def _recommendation_section(report: dict[str, Any]) -> list[str]:
    rec = report.get("recommendation") or {}
    chosen = rec.get("recommended")
    if not chosen:
        return []
    name = chosen["policy"]
    traffic = (report.get("trace") or {}).get("traffic") or {}
    if (name == "session-sticky" and traffic and _no_second_request(traffic)
            and not traffic.get("sessions_inferred")):
        # Without a second request in any session this policy has nothing to keep together.
        name += " (here the same as least-loaded: no session in the log has a second request)"
    lines = [
        "## Recommendation",
        "",
        f"**{name} on {_n(chosen['n_replicas'], 'replica')}** — {rec.get('reason', '')}",
        "",
    ]
    for note in recommendation_notes(report):
        lines += [note.text, ""]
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
    if report.get("cost"):
        lines += [report["cost"], ""]
    named = _profile_line(report.get("profile") or {})
    if named:
        lines += [named, ""]
    return lines


def _profile_line(profile: dict[str, Any]) -> str | None:
    """Name the timing profile under the table: every number above depends on it."""
    if not profile.get("name"):
        return None
    setup = ", ".join(str(profile[key]) for key in ("gpu", "model") if profile.get(key))
    if profile.get("engine_version"):
        setup += f"{', ' if setup else ''}vLLM {profile['engine_version']}"
    state = "calibrated" if profile.get("calibrated") else "not calibrated"
    return f"Profile: `{profile['name']}`{f' ({setup})' if setup else ''}, {state}."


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
