"""The replay workflow: size a fleet of replicas for a trace and recommend a routing policy.

This is the application layer shared by `kvsim replay` and the in-browser page. It validates the
options, loads the trace, timing profile and cost model, sweeps policies and replica counts,
recommends a configuration, and optionally checks how firm the replica count is and how close it
sits to saturation. It raises `ConfigError` for bad input and never prints or exits, so each front
end presents the same report in its own way.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import math
import shutil
import statistics
import tempfile
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from . import policies as policy_registry
from .eval.cost import CostModel, UnfilledCostModel
from .eval.edge import edge_check
from .eval.recommend import recommend
from .eval.spread import replica_spread
from .eval.sweep import RunCallback, sweep
from .profiles import assumed_by_calibration, longest_prompt_measured
from .sim.cost_model import (
    UNCALIBRATED_DEFAULT,
    CostProfile,
    replicate_profiles,
    resolve_profile,
)
from .traces import adapters
from .traces.schema import NormalizedRequest, TraceStats

__all__ = [
    "DEFAULT_TPOT_SLO_MS",
    "MAX_SEEDS",
    "ConfigError",
    "ProgressCallback",
    "ReplayOptions",
    "ReplayReport",
    "apply_overrides",
    "check_fits",
    "describe_slo",
    "load_cost_model",
    "load_profile",
    "parse_replicas",
    "read_trace",
    "replay",
    "resolve_policies",
    "takes_token_scale",
    "traffic_summary",
]

DEFAULT_TPOT_SLO_MS = 100.0
"""p95 time per output token allowed when the cost model sets none: MLPerf's pair for a 2 s TTFT."""

MAX_SEEDS = 1000
"""The most repeats of one run. Each repeat is a full simulation, so more is a typo."""

MAX_GPU_PRICE_USD = 1e6
"""The highest price of one GPU per hour that the option takes, as for the cost model's own."""

MAX_REPLICA_COUNTS = 1024
"""The most replica counts one sweep may ask for, so that a typo cannot exhaust the memory."""

MAX_REPLICAS = 1024
"""The largest fleet one run may simulate. Each replica holds its own cache in memory."""

TOKEN_SCALE_RANGE = (1e-6, 1.0)
"""A scale above 1 would invent tokens, and one below a millionth leaves nothing to replay."""

MAX_FLEET_BLOCKS = 20_000_000
"""Replicas times KV blocks, for the largest fleet of a run. A block costs about 150 bytes of
memory, so this is about 3 GB. A T4 profile has 1,537 blocks: 1,024 replicas are 1.6 million."""

SPREAD_UNAVAILABLE = (
    "This profile has no per-repeat fits, so the spread of these replica counts cannot be shown. "
    "For scale: three calibrations of one GPU type all gave a count at 91 of 144 points, the same "
    "one at 62 and within one replica at 86; at 9 more they disagreed on whether the target could "
    "be held at all. A profile that `kvsim calibrate` writes with two or more repeats (its "
    "default is three) includes its own spread; even then, allow one replica more."
)

NOT_CALIBRATED_WARNING = (
    "NOT CALIBRATED. This profile's timings were measured on a live engine, but its cache check "
    "did not pass: the cache model does not predict that engine. Do not use the hit rates, nor a "
    "replica count or a rupee figure, which depend on them. The profile's _source.check says "
    "what differed. Check the block size and the engine version, and calibrate again."
)

ProgressCallback = Callable[[str, int, int], None]
"""Receives (stage, runs done, runs in the stage); stages are "sweep", "spread" and "edge"."""


class ConfigError(ValueError):
    """Invalid options, or an input file that cannot be used."""


@dataclass(frozen=True)
class ReplayOptions:
    """Settings for one replay; the defaults match `kvsim replay`."""

    policies: str = "all"
    replicas: str = "1-8"
    seeds: int = 5
    # None is the profile's block size. A value that is not the profile's is refused.
    block_size: int | None = None
    trace_format: str = "vllm-jsonl"
    cost_model: str | None = None
    profile: str | None = None
    ttft_slo_ms: float | None = None
    # None keeps the cost model's per-token limit, or DEFAULT_TPOT_SLO_MS when it sets none. A
    # number replaces the cost model's, and 0 turns the per-token half off.
    tpot_slo_ms: float | None = None
    gpu_price_per_hour_usd: float | None = None
    edge_check: bool = True
    spread: bool = True
    # The factor on every token count, for the readers that take one. None keeps the reader's own.
    token_scale: float | None = None


@dataclass
class ReplayReport:
    """Everything a replay produced. `kvsim replay --format json` writes this and the notes."""

    trace: dict[str, Any]
    profile: dict[str, Any]
    points: list[dict[str, Any]]
    recommendation: dict[str, Any]
    slo: str | None
    replica_spread: dict[str, Any] | None
    replica_spread_note: str | None
    edge: dict[str, Any] | None
    prompt_range: dict[str, Any] | None = None
    targets: dict[str, Any] | None = None
    cost: str | None = None

    @property
    def calibrated(self) -> bool:
        return bool(self.recommendation.get("calibrated"))

    def as_dict(self) -> dict[str, Any]:
        return {
            "trace": self.trace,
            "profile": self.profile,
            "points": self.points,
            "recommendation": self.recommendation,
            "slo": self.slo,
            "replica_spread": self.replica_spread,
            "replica_spread_note": self.replica_spread_note,
            "edge": self.edge,
            "prompt_range": self.prompt_range,
            "targets": self.targets,
            "cost": self.cost,
        }


def parse_replicas(spec: str) -> list[int]:
    """Parse "1-8" or "1,2,4,8" into replica counts, each once and in rising order."""
    spec = spec.strip()
    try:
        if "-" in spec and "," not in spec:
            lo, hi = (_count(x) for x in spec.split("-", 1))
            counts: range | list[int] = range(lo, hi + 1)
            asked = hi - lo + 1
        else:
            counts = [_count(x) for x in spec.split(",") if x.strip()]
            asked = len(counts)
    except ValueError:
        raise ConfigError(f"could not parse replicas {spec!r}; use '1-8' or '1,2,4'") from None
    # Checked before the list is made: "1-99999999999999" would fill the memory first.
    if asked > MAX_REPLICA_COUNTS:
        raise ConfigError(f"replicas {spec!r} asks for {asked:,} replica counts. Ask for at most "
                          f"{MAX_REPLICA_COUNTS:,}.")
    if not counts or any(n < 1 for n in counts):
        raise ConfigError(f"replicas {spec!r} must be one or more positive integers")
    if max(counts) > MAX_REPLICAS:
        raise ConfigError(f"replicas {spec!r} asks for a fleet of {max(counts):,}. The largest "
                          f"fleet is {MAX_REPLICAS:,} replicas.")
    return sorted(set(counts))


def _count(text: str) -> int:
    """A replica count as plain digits. `int()` would also read "1_0" as 10."""
    text = text.strip()
    digits = text[1:] if text[:1] in ("+", "-") else text
    if not (digits.isascii() and digits.isdigit()):
        raise ValueError(text)
    return int(text)


def resolve_policies(spec: str) -> list[str]:
    """Return the policy names for "all" or a comma-separated list, rejecting unknown names."""
    try:
        names = policy_registry.resolve(spec)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    if not names:
        raise ConfigError("choose at least one routing policy")
    return names


def load_cost_model(spec: str | None) -> CostModel | None:
    """Load a cost model from a file, or the shipped one for "default"; None without a spec."""
    if not spec:
        return None
    try:
        return CostModel.from_yaml(spec)
    except UnfilledCostModel as exc:
        raise ConfigError(str(exc)) from None
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" (line {mark.line + 1})" if mark is not None else ""
        problem = getattr(exc, "problem", None) or ""
        # The loader's own refusal says what is wrong. YAML's messages are for YAML's authors.
        what = problem if problem.startswith("the key ") else "it is not valid YAML"
        raise ConfigError(f"could not read cost model {spec!r}: {what}{where}") from None
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ConfigError(f"could not read cost model {spec!r}: {exc}") from None
    except RecursionError:
        raise ConfigError(f"could not read cost model {spec!r}: it is nested too deeply to be "
                          "one") from None


def load_profile(spec: str | None) -> CostProfile:
    """Load a timing profile from a file or a shipped name; the uncalibrated default without one."""
    if not spec:
        return UNCALIBRATED_DEFAULT
    try:
        return resolve_profile(spec)
    except (OSError, TypeError, ValueError) as exc:
        raise ConfigError(f"could not read profile {spec!r}: {exc}") from None
    except RecursionError:
        raise ConfigError(f"could not read profile {spec!r}: it is nested too deeply to be "
                          "one") from None


def apply_overrides(
    cost: CostModel | None,
    *,
    ttft_slo_ms: float | None,
    tpot_slo_ms: float | None = None,
    gpu_price_per_hour_usd: float | None = None,
) -> tuple[CostModel | None, bool, bool]:
    """Apply the option-level SLO limits and GPU price to the cost model.

    A limit or a price given as an option replaces the cost model's. For the per-token limit, 0
    turns that half off, and None keeps the cost model's own limit, or `DEFAULT_TPOT_SLO_MS` when
    it sets none. A GPU price is the price of one GPU, so it also sets one GPU per instance.

    Returns:
        The cost model, whether the first-token limit came from the options, and whether the
        per-token limit did (the option, or the default that stands in for a missing one).

    Raises:
        ConfigError: a limit or the price is not a finite number in range, with or without a cost
            model.
    """
    if ttft_slo_ms is not None and not _finite_above(ttft_slo_ms, 0):
        raise ConfigError("the first-token limit must be a positive number of milliseconds")
    if gpu_price_per_hour_usd is not None and not (
            _finite_above(gpu_price_per_hour_usd, 0)
            and gpu_price_per_hour_usd <= MAX_GPU_PRICE_USD):
        raise ConfigError("the GPU price must be a positive number of US dollars per hour, at "
                          f"most {MAX_GPU_PRICE_USD:,.0f}")
    if tpot_slo_ms is not None and not (math.isfinite(tpot_slo_ms) and tpot_slo_ms >= 0):
        raise ConfigError("the per-token limit must be 0 or a positive number of milliseconds")
    if cost is None:
        given = [name for name, value in (("the first-token limit", ttft_slo_ms),
                                          ("the per-token limit", tpot_slo_ms),
                                          ("the GPU price", gpu_price_per_hour_usd))
                 if value is not None]
        if given:
            # Without a cost model there is no target and no price to replace, and the setting
            # would be dropped without a word.
            raise ConfigError(f"{given[0]} needs a cost model to apply to. Add `--cost-model "
                              "default`, or the path of your own. Without a cost model no target "
                              "is applied and no cost is computed.")
        return None, False, False
    ttft_from_options = ttft_slo_ms is not None
    if ttft_from_options:
        cost = dataclasses.replace(cost, ttft_p95_slo_ms=float(ttft_slo_ms))
    if gpu_price_per_hour_usd is not None:
        cost = dataclasses.replace(cost, price_per_hour_usd=float(gpu_price_per_hour_usd),
                                   gpus_per_instance=1, sku="one GPU (--gpu-price-usd)")
    if tpot_slo_ms is None:
        tpot_from_options = cost.tpot_p95_slo_ms is None
        if tpot_from_options:
            cost = dataclasses.replace(cost, tpot_p95_slo_ms=DEFAULT_TPOT_SLO_MS)
    else:
        # An option that repeats the cost model's own limit changes nothing and is not named.
        tpot_from_options = tpot_slo_ms > 0 and float(tpot_slo_ms) != cost.tpot_p95_slo_ms
        cost = dataclasses.replace(cost, tpot_p95_slo_ms=float(tpot_slo_ms) or None)
    return cost, ttft_from_options, tpot_from_options


def limit_ms(value: float) -> str:
    """A limit as it was given: 90.6 is not printed as 91, which a row of 90.8 would then meet."""
    return f"{value:,.10g}"


def describe_slo(
    cost: CostModel | None, *, ttft_from_options: bool = False, tpot_from_options: bool = False,
    replaced_tpot_slo_ms: float | None = None, seeds: int = 1,
) -> str | None:
    """State the SLO that "meets SLO" was decided on, or None when there is no cost model.

    Args:
        replaced_tpot_slo_ms: The cost model's own per-token limit, when an option replaced it or
            turned it off.
        seeds: Seeds in the run. With more than one, a row of the table is a mean, and it can
            be within both limits and still not meet the SLO. The sentence says why.
    """
    if cost is None:
        return None
    first = limit_ms(cost.ttft_p95_slo_ms)
    if cost.tpot_p95_slo_ms is None:
        sentence = (f"SLO: p95 time to first token ≤ {first} ms. The time per "
                    "output token is shown but not part of it (`--tpot-slo-ms 0`): read these "
                    "replica counts as a lower bound for anything that has to stream at a usable "
                    "speed.")
        if replaced_tpot_slo_ms is not None:
            sentence += (f" The cost model's own limit of {limit_ms(replaced_tpot_slo_ms)} ms per "
                         "token was turned off by that option.")
    else:
        sentence = (f"SLO: p95 time to first token ≤ {first} ms and p95 time "
                    f"per output token ≤ {limit_ms(cost.tpot_p95_slo_ms)} ms.")
    if ttft_from_options:
        sentence += " The first-token limit was set with `--ttft-slo-ms`."
    if tpot_from_options and replaced_tpot_slo_ms is not None:
        sentence += (" The per-token limit was set with `--tpot-slo-ms`. It replaces the cost "
                     f"model's {limit_ms(replaced_tpot_slo_ms)} ms.")
    elif tpot_from_options:
        sentence += (" The per-token limit is this command's (`--tpot-slo-ms`; 0 sizes on the "
                     "first token alone); the cost model sets none.")
    if seeds > 1:
        sentence += (f" Each row is the mean over the {seeds} seeds, and it meets the SLO only "
                     "when every seed does.")
    return sentence


def describe_cost(cost: CostModel | None, *, price_from_options: bool = False) -> str | None:
    """State what the rupee figures were computed with, or None when there is no cost model."""
    if cost is None:
        return None
    what = "one GPU (`--gpu-price-usd`)" if price_from_options else f"one {cost.sku}"
    sentence = ("Cost: rupees per 1,000 requests that met the SLO, at "
                f"${cost.price_per_hour_usd:,.10g} an hour for {what} and "
                f"₹{cost.usd_to_inr:,.10g} a "
                "dollar.")
    if cost.gpus_per_instance > 1:
        sentence += (f" One instance holds {cost.gpus_per_instance} GPUs and is paid for whole, "
                     "so the replica count is rounded up to whole instances.")
    return sentence


def takes_token_scale(trace_format: str) -> bool:
    """Whether the named reader can scale token counts, as its signature says."""
    reader = adapters.REGISTRY.get(trace_format)
    return reader is not None and "token_scale" in inspect.signature(reader.read).parameters


def read_trace(
    path: str | Path, trace_format: str, block_size: int, token_scale: float | None = None
) -> tuple[list[NormalizedRequest], dict[str, Any]]:
    """Read a trace with the named adapter; return its requests and the reader's statistics.

    Args:
        token_scale: The factor on every token count, for a reader that takes one. None keeps the
            reader's own default.
    """
    if trace_format not in adapters.REGISTRY:
        raise ConfigError(f"unknown trace format {trace_format!r}; available: "
                          f"{', '.join(sorted(adapters.REGISTRY))}")
    kwargs: dict[str, Any] = {}
    if token_scale is not None:
        if not takes_token_scale(trace_format):
            scalable = sorted(name for name in adapters.REGISTRY if takes_token_scale(name))
            raise ConfigError(f"--token-scale works only with the {', '.join(scalable[:-1])} and "
                              f"{scalable[-1]} formats. {a_or_an(trace_format).capitalize()} "
                              "trace is read at its recorded size.")
        low, high = TOKEN_SCALE_RANGE
        if not (math.isfinite(token_scale) and low <= token_scale <= high):
            raise ConfigError(f"--token-scale must be a number from {low:g} to {high:g}")
        kwargs["token_scale"] = token_scale
    stats = TraceStats()
    where = f"could not read trace {str(path)!r}"
    try:
        with _readable(path) as source:
            trace = list(adapters.get(trace_format).read(str(source), block_size=block_size,
                                                         stats=stats, **kwargs))
    except OSError as exc:
        raise ConfigError(f"{where}: {exc}") from None
    except EOFError:  # a compressed file cut short
        raise ConfigError(f"{where}: the file ends early") from None
    except zlib.error:
        raise ConfigError(f"{where}: the file is damaged or ends early") from None
    except (ValueError, OverflowError) as exc:
        # A setting the reader cannot use, such as its token scale, or times that are not seconds.
        raise ConfigError(f"{where}: {exc}") from None
    if not trace:
        raise ConfigError(_nothing_usable(path, trace_format, stats))
    info = stats.as_dict()
    info["traffic"] = traffic_summary(trace, stats.content_facts)
    if trace_format in SESSIONS_INFERRED:
        info["traffic"]["sessions_inferred"] = True
    if stats.fields_read:
        info["fields_read"] = dict(stats.fields_read)
    return trace, info


SESSIONS_INFERRED = frozenset({"mooncake"})
"""Formats with no session id: their reader works the sessions out, and the report says so."""


@contextlib.contextmanager
def _readable(path: str | Path) -> Iterator[Path]:
    """Give a path that can be read more than once.

    Some readers read a file twice. A pipe, such as /dev/stdin, can be read once, and the second
    read would find it empty. It is copied to a file first, which is removed afterwards.
    """
    source = Path(path)
    if not source.exists() or source.is_file() or source.is_dir():
        yield source
        return
    with tempfile.NamedTemporaryFile(suffix="".join(source.suffixes)) as copy:
        with source.open("rb") as stream:
            shutil.copyfileobj(stream, copy)
        copy.flush()
        yield Path(copy.name)


def _nothing_usable(path: str | Path, trace_format: str, stats: TraceStats) -> str:
    """Why a file gave no request, in words: the reasons counted, and the format that was tried."""
    if not stats.skipped_lines:
        return f"no usable requests in {str(path)!r}: the file has no records"
    reasons = ", ".join(f"{n:,} {reason}" for reason, n in sorted(stats.skip_reasons.items()))
    others = ", ".join(name for name in sorted(adapters.REGISTRY) if name != trace_format)
    count = stats.skipped_lines
    return (f"no usable requests in {str(path)!r}: "
            f"{'the one record was' if count == 1 else f'all {count:,} records were'} skipped "
            f"({reasons}). It was read as {a_or_an(trace_format)} log. If it is another kind, "
            f"choose that format: {others} (`--format-in` on the command line).")


def a_or_an(name: str) -> str:
    """"an agentx", "a mooncake": the name with the article it takes in a sentence."""
    return f"{'an' if name[:1].lower() in 'aeiou' else 'a'} {name}"


def traffic_summary(trace: list[NormalizedRequest],
                    content_facts: dict[str, int] | None = None) -> dict[str, Any]:
    """What was read, in the terms a user can check against the log: sessions, span and tokens.

    A unit error in the timestamps, one stray time, a field that is not a session id, or a log
    that holds its requests twice each show here before they show in the answer.

    Args:
        content_facts: The repeats and shared times that the reader counted on the whole
            prompts. A request keeps only the hashes of its full blocks, so two prompts that
            differ after their last full block look the same here. Without the reader's counts
            the requests are compared as they are.
    """
    sizes: dict[str, int] = {}
    seen: set[tuple] = set()
    at_time: dict[float, int] = {}
    repeated = 0
    for r in trace:
        if r.session_id is not None:
            sizes[r.session_id] = sizes.get(r.session_id, 0) + 1
        same = (r.arrival_ts, r.session_id, r.block_hashes, r.prompt_tokens, r.output_tokens)
        if same in seen:
            repeated += 1
        else:
            at_time[r.arrival_ts] = at_time.get(r.arrival_ts, 0) + 1
        seen.add(same)
    times = [r.arrival_ts for r in trace]
    shared = sum(n for n in at_time.values() if n > 1)
    whole = all(float(t).is_integer() for t in times)
    if content_facts is not None:
        repeated = content_facts["same_as_an_earlier_request"]
        shared = content_facts["at_a_shared_arrival_time"]
        whole = content_facts.get("times_in_whole_seconds", whole)
    largest = max(sizes, key=lambda sid: (sizes[sid], sid), default=None)
    return {
        "sessions": len(sizes),
        "requests_without_session_id": sum(r.session_id is None for r in trace),
        "largest_session": max(sizes.values(), default=0),
        "largest_session_id": largest,
        "median_session": statistics.median(sizes.values()) if sizes else 0,
        "answers_of_zero_tokens": sum(r.output_tokens == 0 for r in trace),
        "same_as_an_earlier_request": repeated,
        # A clock in whole seconds puts several requests on one time. They are replayed as one
        # burst, in the file's order. A request held twice in the log is not counted here.
        "at_a_shared_arrival_time": shared,
        "times_in_whole_seconds": whole,
        "duration_s": round(max(times) - min(times), 3),
        "prompt_tokens": sum(r.prompt_tokens for r in trace),
        "output_tokens": sum(r.output_tokens for r in trace),
    }


def check_fleet(replicas: int, profile: CostProfile) -> None:
    """Refuse a fleet that would not fit in memory: too many replicas, or too many KV blocks.

    Every replica keeps its whole cache in memory from the start, however short the trace is. A
    mistyped replica count, or a profile with a `kv_cache_blocks` a thousand times too large,
    would otherwise fill the machine's memory before the first request.
    """
    if replicas > MAX_REPLICAS:
        raise ConfigError(f"a fleet of {replicas:,} replicas was asked for. The largest fleet is "
                          f"{MAX_REPLICAS:,} replicas.")
    blocks = replicas * profile.kv_cache_blocks
    if blocks > MAX_FLEET_BLOCKS:
        raise ConfigError(
            f"{replicas:,} replicas with {profile.kv_cache_blocks:,} KV blocks each are "
            f"{blocks:,} blocks to keep in memory. The most is {MAX_FLEET_BLOCKS:,}, about 3 GB. "
            "Use fewer replicas, or check the profile's kv_cache_blocks.")


def check_fits(trace: list[NormalizedRequest], profile: CostProfile, trace_format: str,
               info: dict[str, Any] | None = None) -> None:
    """Refuse a trace with a request that one replica of the profile can never hold.

    vLLM does not start when its longest context does not fit the KV cache, and the simulator
    stops at the first such request. Blocks are counted as the engine counts them: whole blocks
    for the prompt and the output, of a cache that keeps one block for itself.

    Args:
        info: The reader's statistics. When answer lengths were taken from `max_tokens`, the
            message says so, because a large limit alone makes a request too long.
    """
    size = profile.block_size
    usable = profile.kv_cache_blocks - 1
    needs = [r.prompt_tokens + r.output_tokens for r in trace]
    too_long = [n for n in needs if -(-n // size) > usable]
    if not too_long:
        return
    # A count that went wrong in the file can have hundreds of digits.
    longest = f"{max(too_long):,}" if max(too_long) < 10**15 else "more than 10^15"
    message = (f"{len(too_long):,} of {len(trace):,} requests "
               f"{'needs' if len(too_long) == 1 else 'need'} more KV cache than one replica of "
               f"this profile holds. The longest needs {longest} tokens (prompt and "
               f"answer), and a replica holds {usable * size:,}. vLLM would not start with a "
               "context this long on this GPU. Use a profile measured with more KV cache")
    if takes_token_scale(trace_format):
        message += ", or read the trace with a smaller --token-scale"
    message += "."
    limits = ((info or {}).get("assumed") or {}).get("max_tokens_as_output_length")
    if limits:
        message += (f" {limits:,} requests have no answer length in the log, so their "
                    "`max_tokens` limit was used as the length. A large limit alone can make a "
                    "request too long: add the real answer lengths to the log.")
    raise ConfigError(message)


def replay(
    trace_path: str | Path,
    options: ReplayOptions | None = None,
    *,
    progress: ProgressCallback | None = None,
) -> ReplayReport:
    """Replay a trace through every requested policy and replica count, and recommend one.

    Raises:
        ConfigError: an option is invalid, or the trace, profile or cost model cannot be used.
    """
    options = options or ReplayOptions()
    names = resolve_policies(options.policies)
    replica_counts = parse_replicas(options.replicas)
    if not 1 <= options.seeds <= MAX_SEEDS:
        raise ConfigError(f"seeds must be from 1 to {MAX_SEEDS:,}: each is one more run of "
                          "every policy and replica count")
    seeds = tuple(range(options.seeds))
    from_file = load_cost_model(options.cost_model)
    cost, ttft_from_options, tpot_from_options = apply_overrides(
        from_file,
        ttft_slo_ms=options.ttft_slo_ms,
        tpot_slo_ms=options.tpot_slo_ms,
        gpu_price_per_hour_usd=options.gpu_price_per_hour_usd,
    )
    # The cost model's own per-token limit, when the option replaced it or turned it off.
    replaced_tpot = None
    if (from_file is not None and options.tpot_slo_ms is not None
            and from_file.tpot_p95_slo_ms not in (None, cost.tpot_p95_slo_ms)):
        replaced_tpot = from_file.tpot_p95_slo_ms
    profile = load_profile(options.profile)
    if options.block_size is not None and options.block_size != profile.block_size:
        raise ConfigError(f"block size {options.block_size} does not match the profile's block "
                          f"size {profile.block_size} ({profile.name}). Leave --block-size out "
                          "to use the profile's")
    check_fleet(max(replica_counts), profile)
    trace, info = read_trace(trace_path, options.trace_format, profile.block_size,
                             token_scale=options.token_scale)
    check_fits(trace, profile, options.trace_format, info)
    policy_kwargs = policy_options(names, cost)

    points, _ = sweep(
        trace,
        policies=names,
        replica_counts=replica_counts,
        seeds=seeds,
        profile=profile,
        cost=cost,
        trace_info=info,
        on_run=_stage(progress, "sweep", len(names) * len(replica_counts) * len(seeds)),
        policy_kwargs=policy_kwargs,
    )
    # The fewest replicas that meet the SLO, not the lowest rupees per 1,000 requests: see
    # `recommend`. The stored sweeps call it without `by_fleet` and keep their picks.
    rec = recommend(points, **({"slo": cost.slo_label,
                                "gpus_per_instance": cost.gpus_per_instance, "by_fleet": True,
                                "limits_ms": (cost.ttft_p95_slo_ms, cost.tpot_p95_slo_ms)}
                               if cost is not None else {}))

    spread, spread_note = None, None
    if cost is not None and profile.calibrated and options.spread:
        replicates = replicate_profiles(options.profile)
        if replicates:
            spread = replica_spread(
                trace,
                policies=names,
                replica_counts=replica_counts,
                seeds=seeds,
                cost=cost,
                pooled_points=points,
                replicates=replicates,
                trace_info=info,
                on_run=_stage(progress, "spread",
                              len(replicates) * len(names) * len(replica_counts) * len(seeds)),
                policy_kwargs=policy_kwargs,
            )
        else:
            spread_note = SPREAD_UNAVAILABLE

    edge = None
    if cost is not None and rec.chosen is not None and rec.chosen.meets_slo and options.edge_check:
        edge = edge_check(trace, chosen=rec.chosen, seeds=seeds, profile=profile, cost=cost,
                          trace_info=info, on_run=_stage(progress, "edge", len(seeds)),
                          policy_kwargs=policy_kwargs)

    recommendation, provenance = rec.as_dict(), profile.provenance()
    assumed = assumed_by_calibration(options.profile)
    if assumed:
        provenance["assumed"] = assumed
    if not profile.calibrated and measured_on_an_engine(profile):
        # One warning in both places: a measured profile that failed its check is not a guess.
        recommendation["WARNING"] = provenance["WARNING"] = NOT_CALIBRATED_WARNING
    if not (rec.chosen is not None and rec.chosen.meets_slo
            and rec.baseline is not None and rec.baseline.meets_slo):
        # A cost difference means something only between two configurations that both meet the
        # SLO. Against a baseline that missed it, the number would compare two different things.
        recommendation["inr_delta_pct_vs_baseline"] = None
        recommendation["replica_delta_vs_baseline"] = None
    return ReplayReport(
        trace=info,
        profile=provenance,
        points=[p.as_dict() for p in points],
        recommendation=recommendation,
        slo=describe_slo(cost, ttft_from_options=ttft_from_options,
                         tpot_from_options=tpot_from_options,
                         replaced_tpot_slo_ms=replaced_tpot, seeds=len(seeds)),
        replica_spread=spread,
        replica_spread_note=spread_note,
        edge=edge,
        prompt_range=prompt_range(trace, options.profile),
        targets=targets(cost),
        cost=describe_cost(cost,
                           price_from_options=options.gpu_price_per_hour_usd is not None),
    )


def policy_options(names: list[str], cost: CostModel | None) -> dict[str, dict[str, Any]]:
    """Options that a policy takes from the run: its name, then the options.

    `smetric-local` keeps a session on its replica while that replica meets a first-token
    deadline. The deadline is the run's first-token target, so that a target of 500 ms is not
    routed for one of 2 s. Without a cost model there is no target, and the policy keeps its own
    2 s.
    """
    if cost is None or "smetric-local" not in names:
        return {}
    return {"smetric-local": {"ttft_slo_s": cost.ttft_p95_slo_ms / 1000.0}}


def targets(cost: CostModel | None) -> dict[str, Any] | None:
    """The limits and the prices that the report's answers were computed with."""
    if cost is None:
        return None
    return {"ttft_p95_ms": cost.ttft_p95_slo_ms, "tpot_p95_ms": cost.tpot_p95_slo_ms,
            "price_per_hour_usd": cost.price_per_hour_usd, "usd_to_inr": cost.usd_to_inr,
            "gpus_per_instance": cost.gpus_per_instance, "sku": cost.sku}


def measured_on_an_engine(profile: CostProfile) -> bool:
    """Whether the profile names what it was measured on, as one from `kvsim calibrate` does."""
    return bool(profile.engine_version or profile.gpu or profile.model)


def prompt_range(trace: list[NormalizedRequest], profile: str | None) -> dict[str, Any] | None:
    """How many prompts are longer than any the profile was timed on; None if it does not say."""
    longest = longest_prompt_measured(profile) if profile else None
    if longest is None:
        return None
    lengths = [r.prompt_tokens for r in trace]
    return {"longest_measured": longest, "longest_here": max(lengths, default=0),
            "requests": len(lengths), "requests_longer": sum(n > longest for n in lengths),
            # While it generates, a request's context grows by its answer. A long answer after a
            # short prompt is timed beyond the measured range too.
            "requests_longer_with_answer": sum(r.prompt_tokens + r.output_tokens > longest
                                               for r in trace)}


def _finite_above(value: float, least: float) -> bool:
    return math.isfinite(value) and value > least


def _stage(progress: ProgressCallback | None, stage: str, total: int) -> RunCallback | None:
    """Adapt a progress callback to the per-run callback of one stage."""
    if progress is None:
        return None
    done = 0
    progress(stage, done, total)

    def on_run() -> None:
        nonlocal done
        done += 1
        progress(stage, done, total)

    return on_run
