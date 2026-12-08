"""The `kvsim` command line.

    kvsim generate  --out trace.jsonl --sessions 100 --turns 4 --rate 0.5
    kvsim replay    trace.jsonl --policies all --replicas 1-8 \\
                    --profile t4-qwen3-4b-vllm0.30.0-ctx --cost-model default
    kvsim crossover --sharing 0.1,0.3 --rates 0.25,0.5 --profile t4-qwen3-4b-vllm0.30.0-ctx
    kvsim calibrate --engine http://localhost:8000 --out mine.json

Invalid options fail at startup, before any simulation runs.

Exit codes: 0 for an answer, 1 for an option or an input file that cannot be used, 2 for a command
line that cannot be parsed and for an engine that could not be measured. `kvsim calibrate` exits
with 3 when it wrote a profile that is not calibrated. A command stopped with Ctrl-C exits with
130.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Self

from . import __version__
from .eval.sweep import OVER_CAPACITY_MS, crossover_sweep, longest_request
from .profiles import longest_prompt_measured
from .report import json_report, render_markdown, to_json
from .service import (
    DEFAULT_TPOT_SLO_MS,
    MAX_SEEDS,
    ConfigError,
    ReplayOptions,
    check_fleet,
    load_profile,
    measured_on_an_engine,
    replay,
    resolve_policies,
)
from .traces import adapters
from .traces.generator import AgenticWorkload

EXIT_NOT_CALIBRATED = 3
"""`kvsim calibrate` wrote a profile, and its cache check did not pass."""

PROFILE_HELP = (
    "a profile .json, or a shipped profile's name: t4-qwen3-4b-vllm0.30.0-ctx (checked against "
    "live latency) or t4-qwen3-4b-vllm0.30.0 (the first one, optimistic on long prompts)"
)

UNCALIBRATED_BANNER = """
Warning: uncalibrated cost profile; no live engine has been measured.
  Usable:     as a first look at how the routing policies differ on this traffic.
  Not usable: the millisecond and rupee figures, which are shapes, not predictions; nor the
              policy ranking and the replica count as they stand: both change with the hardware.
  Fix:        kvsim calibrate --engine <your vLLM URL> --out mine.json, then --profile mine.json
"""

NOT_CALIBRATED_BANNER = """
Warning: this profile is not calibrated. Its timings were measured on a live engine, but its cache
check did not pass, so the cache model does not predict that engine.
  Usable:     the latencies, as a rough guide.
  Not usable: the hit rates, and the replica counts and rupee figures that depend on them.
  Fix:        read _source.check in the profile. Check --block-size and the engine version, and
              run kvsim calibrate again.
"""


def cmd_replay(args: argparse.Namespace) -> int:
    _check_out(args.out, inputs=(args.trace, args.profile, args.cost_model))
    options = ReplayOptions(
        policies=args.policies,
        replicas=args.replicas,
        seeds=args.seeds,
        block_size=args.block_size,
        trace_format=args.format_in,
        cost_model=args.cost_model,
        profile=args.profile,
        ttft_slo_ms=args.ttft_slo_ms,
        tpot_slo_ms=args.tpot_slo_ms,
        gpu_price_per_hour_usd=args.gpu_price_usd,
        edge_check=not args.no_edge_check,
        spread=not args.no_spread,
        token_scale=args.token_scale,
    )
    with _Progress() as progress:
        report = replay(args.trace, options, progress=progress)
    if not report.calibrated:
        measured = any(report.profile.get(k) for k in ("engine_version", "gpu", "model"))
        print(NOT_CALIBRATED_BANNER if measured else UNCALIBRATED_BANNER, file=sys.stderr)
    payload = report.as_dict()
    _emit(json_report(payload) if args.format == "json" else render_markdown(payload), args.out)
    return 0


STAGE_NAMES = {"sweep": "sweep", "spread": "firmness check", "edge": "edge check"}
"""What the stages of a replay are called in its progress lines."""


class _Progress:
    """Say on stderr how far a replay is, once it has run for a while.

    A sweep is hundreds of runs, and with long answers one run can take a minute. The command
    printed nothing until its report, for hours in such a case. A short run stays silent. The
    lines come from a thread of their own, so that one long run does not stop them.
    """

    QUIET_S = 10.0
    """Nothing is printed in the first seconds."""
    EVERY_S = 20.0
    """After that, one line in this time."""

    def __init__(self) -> None:
        self._start = time.monotonic()
        self._state: tuple[str, int, int, float] | None = None  # stage, done, total, its start
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)

    def __call__(self, stage: str, done: int, total: int) -> None:
        began = time.monotonic() if done == 0 or self._state is None or \
            self._state[0] != stage else self._state[3]
        self._state = (stage, done, total, began)

    def _run(self) -> None:
        if self._stop.wait(self.QUIET_S):
            return
        while True:
            line = self.line(time.monotonic())
            if line:
                try:
                    print(line, file=sys.stderr, flush=True)
                except (OSError, ValueError):
                    return
            if self._stop.wait(self.EVERY_S):
                return

    def line(self, now: float) -> str | None:
        """The progress line at this moment, or None before the first stage has begun."""
        if self._state is None:
            return f"reading the trace: {_duration(now - self._start)} so far"
        stage, done, total, began = self._state
        name = STAGE_NAMES.get(stage, stage)
        if done == 0:
            return (f"{name}: the first of {total:,} runs has taken "
                    f"{_duration(now - began)} so far")
        left = (now - began) / done * (total - done)
        return f"{name}: {done:,} of {total:,} runs done, about {_duration(left)} left"


def _duration(seconds: float) -> str:
    """A waiting time in words: seconds, minutes or hours."""
    if seconds < 90:
        return f"{max(seconds, 0):.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} minutes"
    return f"{seconds / 3600:.1f} hours"


def cmd_generate(args: argparse.Namespace) -> int:
    for flag, value in (("--sessions", args.sessions), ("--turns", args.turns),
                        ("--system-prompts", args.system_prompts)):
        if value < 1:
            raise ConfigError(f"{flag} must be at least 1")
    if not 0 <= args.sharing < 1:
        raise ConfigError("--sharing must be at least 0 and below 1")
    _check_out(args.out, required=True)
    out = Path(args.out)
    # A file is written under another name and renamed when it is whole, so that a run that is
    # stopped leaves no trace cut inside a line. A pipe or a device is written as it is.
    part = out if out.exists() and not out.is_file() else out.with_name(out.name + ".part")
    # A `kill` ends the command through the `finally` below, which removes the part file.
    previous = _on_signal(signal.SIGTERM, _terminated)
    try:
        workload = AgenticWorkload(
            n_sessions=args.sessions,
            turns_per_session=args.turns,
            prefix_sharing_ratio=args.sharing,
            arrival_rate=args.rate,
            seed=args.seed,
            n_shared_prefixes=args.system_prompts,
        )
        summary = workload.write_jsonl(part)
        if part != out:
            os.replace(part, out)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    except OSError as exc:
        raise ConfigError(f"could not write {args.out!r}: {exc}") from None
    finally:
        if part != out:
            part.unlink(missing_ok=True)
        if previous is not _NOT_SET:
            _on_signal(signal.SIGTERM, previous)
    print(to_json(summary, indent=2))
    print(f"\nwrote {args.out}")
    return 0


MAX_CROSSOVER_SESSIONS = 100_000
"""`kvsim crossover` holds each generated trace in memory, so its length is bounded."""


def _beyond_the_measured_range(profile: str | None, sharing: list[float],
                               block_size: int) -> str | None:
    """Say when the crossover traffic has prompts longer than the profile was timed on.

    The shared prompt grows with the sharing ratio. At 0.9 a prompt has about 8,000 tokens, and
    a profile timed on prompts of up to 2,000 gives such a prompt a time it never measured.
    `kvsim replay` says this in its report, and this command had no word for it.
    """
    measured = longest_prompt_measured(profile) if profile else None
    if measured is None:
        return None
    longest = {ratio: longest_request(ratio, block_size)[0] for ratio in sharing}
    over = sorted(ratio for ratio, tokens in longest.items() if tokens > measured)
    if not over:
        return None
    return (f"Warning: outside the measured range. At a sharing of "
            f"{', '.join(f'{r:g}' for r in over)} the prompts have up to "
            f"{max(longest[r] for r in over):,} tokens, and this profile was timed on prompts of "
            f"up to {measured:,}. Their timings are extrapolated.")


def cmd_crossover(args: argparse.Namespace) -> int:
    names = resolve_policies(args.policies)
    sharing = _floats(args.sharing, "--sharing")
    if not all(0.0 <= x < 1.0 for x in sharing):
        raise ConfigError("--sharing values must be at least 0 and below 1")
    rates = _floats(args.rates, "--rates")
    if not all(x > 0 for x in rates):
        raise ConfigError("--rates must be numbers above 0, in sessions per second")
    for flag, value, most in (("--replicas", args.replicas, None),
                              ("--seeds", args.seeds, MAX_SEEDS),
                              ("--sessions", args.sessions, MAX_CROSSOVER_SESSIONS)):
        if value < 1:
            raise ConfigError(f"{flag} must be at least 1")
        if most is not None and value > most:
            raise ConfigError(f"{flag} can be at most {most:,}, got {value:,}")
    _check_out(args.out, inputs=(args.profile,))
    profile = load_profile(args.profile)
    check_fleet(args.replicas, profile)
    beyond = _beyond_the_measured_range(args.profile, sharing, profile.block_size)
    if beyond:
        print(beyond, file=sys.stderr, flush=True)
    try:
        rows = crossover_sweep(
            policies=names,
            sharing_ratios=sharing,
            arrival_rates=rates,
            n_replicas=args.replicas,
            seeds=tuple(range(args.seeds)),
            n_sessions=args.sessions,
            profile=profile,
        )
    except ValueError as exc:  # traffic the generator cannot build, or the profile cannot hold
        raise ConfigError(str(exc)) from None
    if not profile.calibrated:
        print(NOT_CALIBRATED_BANNER if measured_on_an_engine(profile) else UNCALIBRATED_BANNER,
              file=sys.stderr)
    over = sum(bool(row.get("over_capacity")) for row in rows)
    if over:
        why = ("The fleet is far over its capacity there, so the winner is only the policy that "
               "queues least. Use lower --rates or more --replicas.")
        if beyond:
            why = ("Either one prompt alone takes that long, because it is longer than the "
                   "profile was timed on (the first warning), or the fleet is far over its "
                   "capacity there and the winner is only the policy that queues least. Use a "
                   "smaller --sharing, lower --rates or more --replicas.")
        print(f"Warning: in {over} of {len(rows)} cells even the best policy has a p95 time to "
              f"first token above {OVER_CAPACITY_MS / 1000:g} s. {why}", file=sys.stderr)
    payload: dict[str, Any] = {"profile": profile.provenance(), "crossover": rows}
    _emit(to_json(payload, indent=2), args.out)
    return 0


_NOT_SET = object()


def _stop_at_once(signum: int, frame: Any) -> None:
    """Ctrl-C during a calibration: end now, with the shell's code for it.

    The decode stage sends several requests at once, each from a thread of its own. Raising in
    the main thread would wait for every one of them, and a request to an engine that has stopped
    answering waits for `--timeout`. Nothing is half-written at this point: the profile is
    written once, after the last request.
    """
    try:
        sys.stderr.write("stopped. No profile was written.\n")
        sys.stderr.flush()
    finally:
        os._exit(130)


def _on_interrupt(handler: Any) -> Any:
    """Set what Ctrl-C does and return what it did before. Only the main thread may set it."""
    return _on_signal(signal.SIGINT, handler)


def _on_signal(signum: int, handler: Any) -> Any:
    """Set a signal's handler and return the one before. Only the main thread may set it."""
    try:
        return signal.signal(signum, handler)
    except ValueError:  # not the main thread: the signal stays as it was
        return _NOT_SET


def _terminated(signum: int, frame: Any) -> None:
    raise SystemExit(143)


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Fit a profile to a running vLLM, check the cache model against it, and write the profile."""
    from .calib.calibrate import (
        MIN_DECODE_TOKENS,
        MIN_TOKEN_IDS,
        CalibrationError,
        Engine,
        calibrate,
    )

    _check_engine(args.engine)
    # Checked now: the measurements take minutes, and a profile that cannot be written loses them.
    _check_out(args.out, required=True)
    lo_hi = _ints(args.token_range, "--token-range")
    if len(lo_hi) != 2 or not 0 <= lo_hi[0] < lo_hi[1]:
        raise ConfigError("--token-range must be two integers LO,HI with LO < HI")
    if args.decode_tokens < MIN_DECODE_TOKENS:
        raise ConfigError(f"--decode-tokens must be at least {MIN_DECODE_TOKENS}: the first tokens "
                          "are left out of the timing, and it measures between tokens")
    # The same for every other option: a bad value must not surface minutes into the run.
    lists = {flag: _ints(getattr(args, flag.lstrip("-").replace("-", "_")), flag)
             for flag in ("--prefill-lengths", "--prefill-cached", "--prefill-new",
                          "--decode-batches", "--decode-contexts")}
    for flag, values in lists.items():
        least = 0 if flag == "--prefill-cached" else 1  # 0: no prompt is timed after a prefix
        if any(v < least for v in values):
            raise ConfigError(f"{flag} must be whole numbers of at least {least}")
    for flag, value, least, most in (("--reps", args.reps, 1, 100),
                                     ("--check-sessions", args.check_sessions, 1, 10_000),
                                     ("--check-turns", args.check_turns, 1, 1_000),
                                     ("--kv-blocks", args.kv_blocks, 2, None),
                                     ("--block-size", args.block_size, 1, None),
                                     ("--max-num-seqs", args.max_num_seqs, 1, None),
                                     ("--seed", args.seed, 0, None)):
        if value is not None and value < least:
            raise ConfigError(f"{flag} must be at least {least}")
        if value is not None and most is not None and value > most:
            raise ConfigError(f"{flag} can be at most {most:,}, got {value:,}")
    if not (math.isfinite(args.timeout) and args.timeout > 0):
        raise ConfigError("--timeout must be a number of seconds above 0")
    if not (math.isfinite(args.max_error) and args.max_error >= 0):
        raise ConfigError("--max-error must be a number of at least 0")
    if lo_hi[1] - lo_hi[0] < MIN_TOKEN_IDS:
        raise ConfigError(f"--token-range must span at least {MIN_TOKEN_IDS:,} token ids, so "
                          "that two random prompts do not share their blocks")
    for flag in ("--prefill-lengths", "--decode-batches", "--decode-contexts"):
        if len(set(lists[flag])) < 2:
            raise ConfigError(f"{flag} needs at least two different values: a cost is fitted "
                              "from the difference between them")
    before = _on_interrupt(_stop_at_once)
    try:
        profile, ok = calibrate(
            Engine(args.engine, timeout_s=args.timeout, api_key=_api_key(args)),
            model=args.model, gpu=args.gpu, name=args.name, kv_blocks=args.kv_blocks,
            block_size=args.block_size, max_num_seqs=args.max_num_seqs,
            prefill_lengths=lists["--prefill-lengths"], reps=args.reps,
            prefill_cached=lists["--prefill-cached"],
            prefill_new=lists["--prefill-new"],
            decode_batches=lists["--decode-batches"],
            decode_contexts=lists["--decode-contexts"],
            decode_tokens=args.decode_tokens, check_sessions=args.check_sessions,
            check_turns=args.check_turns, max_error=args.max_error, seed=args.seed,
            token_range=(lo_hi[0], lo_hi[1]),
            log=_say,
        )
    except CalibrationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        # Reached where the handler could not be set. Requests under way would otherwise hold
        # the command until each of them times out.
        print("stopped. No profile was written.", file=sys.stderr, flush=True)
        os._exit(130)
    except ANSWER_ERRORS as exc:
        print(f"error: {_unknown_answer(exc)}", file=sys.stderr)
        return 2
    finally:
        if before is not _NOT_SET:
            _on_interrupt(before)
    text = json.dumps(profile, indent=1) + "\n"
    out, kept = Path(args.out), None
    if not ok and _holds_calibrated_profile(out):
        # A run that failed its check must not replace a profile that passed it.
        kept, out = out, out.with_name(f"{out.stem}.not-calibrated{out.suffix}")
    try:
        out.write_text(text, encoding="utf-8")
    except OSError as exc:
        # The measurements took minutes. Print the profile so that they are not lost.
        print(text)
        print(f"error: could not write {str(out)!r}: {exc}. The profile is printed above"
              f"{'' if ok else ' (it is not calibrated)'}: save it to a file.", file=sys.stderr)
        return 2
    if ok:
        print(f"wrote {out} — calibrated. Use it: kvsim replay <trace> --profile {out}")
        return 0
    if kept is not None:
        print(f"{kept} holds a calibrated profile and was left as it is. This run's profile is "
              f"in {out}.", file=sys.stderr)
    check = profile["_source"]["check"]
    if profile["calibration_error"] is None:
        print(f"wrote {out}, not calibrated: the engine reported no prefix-cache hit during "
              "the check, so the cache model could not be compared with it. Its timings are "
              "measured, but its hit rates would not be. Check that prefix caching is on, and use "
              "more --check-sessions or --check-turns. Details are in _source.check.",
              file=sys.stderr)
        return EXIT_NOT_CALIBRATED
    if profile["calibration_error"] > args.max_error:
        why = (f"it missed this engine's hit rate by {profile['calibration_error']:.2%} (limit "
               f"{args.max_error:.2%})")
    elif check["cached_tokens_compared"] > check["cached_tokens_equal"]:
        differing = check["cached_tokens_compared"] - check["cached_tokens_equal"]
        why = (f"{differing} of {check['cached_tokens_compared']} requests' cached-token counts "
               "differ")
    else:
        why = (f"the engine counted {check['measured']['hits']:,.0f} cached tokens in total and "
               f"the model {check['predicted']['hits']:,}. This engine does not report cached "
               "tokens for each request (--enable-prompt-tokens-details), so the total must be "
               "exact")
    print(
        f"wrote {out} — not calibrated: the cache model does not predict this engine; {why}. "
        "Its timings are measured, but its hit rates would not be. Check --block-size and the "
        "engine version; details in _source.check.",
        file=sys.stderr,
    )
    return EXIT_NOT_CALIBRATED


def _holds_calibrated_profile(path: Path) -> bool:
    """Whether the file is a profile that passed its cache check.

    Only a regular file of a profile's size is read: /dev/full, for one, never ends.
    """
    try:
        if not path.is_file() or path.stat().st_size > 50_000_000:
            return False
        return json.loads(path.read_text(encoding="utf-8-sig")).get("calibrated") is True
    except (OSError, ValueError, AttributeError, RecursionError):
        return False


ANSWER_ERRORS = (TypeError, AttributeError, KeyError, IndexError, ValueError)
"""What reading an answer of an unexpected shape can raise, where no check foresaw the shape."""


def _unknown_answer(exc: Exception) -> str:
    return ("the engine answered in a form this command does not know "
            f"({type(exc).__name__}: {exc}). Is it a vLLM server with its OpenAI API?")


def _api_key(args: argparse.Namespace) -> str | None:
    return args.api_key or os.environ.get("VLLM_API_KEY") or None


def _away_from_closed_pipe() -> int:
    """The reader of the output closed it, as `| head` does. Python would say so once more when it
    closes stdout, so stdout is pointed away. Returns the shell's code for it."""
    try:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (OSError, ValueError):
        pass
    return 141


def _say(*parts: object) -> None:
    """A progress line, written at once: through a pipe nothing would show until the end.

    A reader that has closed the pipe, as `| head` does, must not end a calibration: the lines
    are then dropped, and the run goes on to write its profile.
    """
    try:
        print(*parts, flush=True)
    except BrokenPipeError:
        _away_from_closed_pipe()


def cmd_profiles(args: argparse.Namespace) -> int:
    """List the measured profiles, or say how far a setup is from the nearest one."""
    from .profiles import measured_profiles, nearest, render_distance, render_list, setup_of

    for flag, value in (("--block-size", args.block_size), ("--max-num-seqs", args.max_num_seqs)):
        if value is not None and value < 1:
            raise ConfigError(f"{flag} must be at least 1")
    given = {"gpu": args.gpu, "model": args.model, "engine_version": args.engine_version,
             "block_size": args.block_size, "max_num_seqs": args.max_num_seqs}
    if args.engine:
        from .calib.calibrate import CalibrationError, Engine, probe

        _check_engine(args.engine)
        try:
            info = probe(Engine(args.engine, api_key=_api_key(args)), model=args.model,
                         block_size=args.block_size, max_num_seqs=args.max_num_seqs,
                         need_capacity=False)
        except CalibrationError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        except ANSWER_ERRORS as exc:
            print(f"error: {_unknown_answer(exc)}", file=sys.stderr)
            return 2
        # A value the engine did not report is unknown, not the default that stood in for it.
        read = {"model": info.model, "engine_version": info.version,
                "block_size": None if "block_size" in info.assumed else info.block_size,
                "max_num_seqs": None if "max_num_seqs" in info.assumed else info.max_num_seqs}
        given = {k: v if v is not None else read.get(k) for k, v in given.items()}
        for name in ("block_size", "max_num_seqs"):
            if name in info.assumed and given[name] is None:
                print(f"note: the engine does not report {name}. Give it with "
                      f"--{name.replace('_', '-')}.", file=sys.stderr)
    if not any(v is not None for v in given.values()):
        print(render_list(measured_profiles()))
        return 0
    yours = setup_of(**given)
    print(render_distance(yours, *nearest(yours)))
    return 0


def _whole(text: str) -> int:
    """A whole number given for an option. `int` alone reads 1_0 as 10."""
    if "_" in text:
        raise ValueError(text)
    return int(text)


def _number(text: str) -> float:
    """A number given for an option. `float` alone reads 1_0 as 10."""
    if "_" in text:
        raise ValueError(text)
    return float(text)


# argparse names the type in its message: "invalid int value: 'abc'".
_whole.__name__, _number.__name__ = "int", "float"


def _ints(spec: str, flag: str) -> tuple[int, ...]:
    """Parse a comma-separated list of integers given for `flag`."""
    try:
        values = tuple(_whole(x.strip()) for x in spec.split(",") if x.strip())
    except ValueError:
        raise ConfigError(f"could not parse {flag} {spec!r}; use e.g. '1,2,4,8'") from None
    if not values:
        raise ConfigError(f"{flag} is empty")
    return values


def _floats(spec: str, flag: str) -> tuple[float, ...]:
    """Parse a comma-separated list of finite numbers given for `flag`."""
    try:
        values = tuple(_number(x.strip()) for x in spec.split(",") if x.strip())
    except ValueError:
        raise ConfigError(f"could not parse {flag} {spec!r}. Use numbers such as "
                          "'0.1,0.5'") from None
    if not values:
        raise ConfigError(f"{flag} is empty")
    if not all(math.isfinite(v) for v in values):
        raise ConfigError(f"{flag} must be finite numbers")
    return values


def _check_out(out: str | None, *, required: bool = False,
               inputs: tuple[str | None, ...] = ()) -> None:
    """Refuse an output path that cannot be written, before anything runs.

    Args:
        inputs: What the command reads: a trace, a profile, a cost model. Each can be a file or
            a shipped name. The output must not be one of those files, or it would replace it.
    """
    if not out:
        if required:
            raise ConfigError("--out needs a file name")
        return
    path = Path(out)
    for given in inputs:
        try:
            same = bool(given) and path.exists() and Path(given).is_file() \
                and path.samefile(given)
        except OSError:
            same = False
        if same:
            raise ConfigError(f"--out {out!r} is a file this command reads, and the output "
                              "would replace it. Give another file name.")
    if path.is_dir():
        raise ConfigError(f"--out {out!r} is a folder. Give a file name.")
    if not path.parent.exists():
        raise ConfigError(f"--out {out!r}: the folder {str(path.parent)!r} does not exist")
    if not path.parent.is_dir():
        raise ConfigError(f"--out {out!r}: {str(path.parent)!r} is not a folder")
    if not os.access(path if path.exists() else path.parent, os.W_OK):
        raise ConfigError(f"--out {out!r}: no permission to write there")


def _check_engine(url: str) -> None:
    example = "for example http://localhost:8000"
    if not url.lower().startswith(("http://", "https://")):
        raise ConfigError(f"--engine {url!r} must start with http:// or https://, {example}")
    try:
        parts = urllib.parse.urlsplit(url)
        host, _ = parts.hostname, parts.port  # .port raises for a port that is not a number
    except ValueError:
        host = None
    if not host or any(c.isspace() for c in url):
        raise ConfigError(f"--engine {url!r} is not a server address, {example}")


def _emit(text: str, out: str | None) -> None:
    if out:
        try:
            Path(out).write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"could not write {out!r}: {exc}") from None
        print(f"wrote {out}")
    else:
        print(text)


def build_parser() -> argparse.ArgumentParser:
    # No abbreviations: `kvsim replay --seed 1` was read as `--seeds 1`, an option of another
    # meaning, and `--tpot 0` as `--tpot-slo-ms 0`.
    parser = argparse.ArgumentParser(prog="kvsim", description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"kvsim {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("replay", allow_abbrev=False, help="replay a trace through routing policies")
    r.add_argument("trace", help="the log or trace file to replay (.gz is read too)")
    r.add_argument("--policies", default="all",
                   help="comma-separated names, or 'all' for the seven standard policies; the two "
                        "ported published ones are asked for by name: lmetric, smetric-local. "
                        "radix-affinity-balanced@16 runs that policy with a load weight of 16 "
                        "(its own is 1)")
    r.add_argument("--replicas", default="1-8",
                   help="replica counts to try: a range such as 1-8, or a list such as 1,2,4")
    r.add_argument("--seeds", type=_whole, default=5,
                   help="how many times each policy and replica count is run, each with another "
                        "seed for the policies' random tie-breaks (default: %(default)s, at most "
                        f"{MAX_SEEDS:,}). A configuration meets the target only if every run does")
    r.add_argument("--block-size", type=_whole, default=None,
                   help="tokens in one cache block (default: the profile's). A value that is "
                        "not the profile's is refused")
    r.add_argument("--format-in", default="vllm-jsonl", choices=sorted(adapters.REGISTRY),
                   help="the kind of file the trace is (default: %(default)s)")
    r.add_argument("--token-scale", type=_number, default=None,
                   help="factor on every token count, for the agentx, bailian and mooncake "
                        "formats (default: the reader's own, 1/32 for agentx and 1 otherwise)")
    r.add_argument("--cost-model", default=None,
                   help="path to a cost_model.yaml, or 'default' for the shipped, cited one")
    r.add_argument("--profile", default=None, help=PROFILE_HELP)
    r.add_argument("--ttft-slo-ms", type=_number, default=None,
                   help="p95 time to first token allowed, in ms; replaces the cost model's limit")
    r.add_argument("--tpot-slo-ms", type=_number, default=None,
                   help="p95 time per output token allowed, in ms; replaces the cost model's "
                        f"`tpot_p95_ms` (default: the cost model's, or {DEFAULT_TPOT_SLO_MS:g} "
                        "when it sets none, the limit MLPerf pairs with a 2 s first token). 0 "
                        "sizes on the first token alone")
    r.add_argument("--gpu-price-usd", type=_number, default=None,
                   help="price of one GPU per hour in US dollars; replaces the cost model's")
    r.add_argument("--format", default="md", choices=("md", "json"),
                   help="the report as Markdown, or as JSON with the same warnings in `notes`")
    r.add_argument("--out", default=None, help="write the report to this file, not to the screen")
    r.add_argument("--no-edge-check", action="store_true",
                   help="skip the check of how close to saturation the recommended configuration "
                        "sits (one extra run per seed, on timings 5%% slower)")
    r.add_argument("--no-spread", action="store_true",
                   help="skip re-sizing on each repeat of the calibration (one extra sweep per "
                        "repeat); the replica counts are then shown without their spread")
    r.set_defaults(func=cmd_replay)

    g = sub.add_parser("generate", allow_abbrev=False, help="write a synthetic agentic trace")
    g.add_argument("--out", required=True, help="the file to write, in the vllm-jsonl format")
    g.add_argument("--sessions", type=_whole, default=200,
                   help="how many conversations (default: %(default)s)")
    g.add_argument("--turns", type=_whole, default=6,
                   help="requests in each conversation; each re-sends all that came before "
                        "(default: %(default)s)")
    g.add_argument("--sharing", type=_number, default=0.6,
                   help="share of an average prompt that is the shared system prompt, from 0 to "
                        "below 1 (default: %(default)s)")
    g.add_argument("--rate", type=_number, default=10.0,
                   help="new conversations per second (default: %(default)s)")
    g.add_argument("--system-prompts", type=_whole, default=1,
                   help="distinct shared system prompts (tenants), drawn Zipf-like per session")
    g.add_argument("--seed", type=_whole, default=0,
                   help="seed of the arrival times: the same seed gives the same file "
                        "(default: %(default)s)")
    g.set_defaults(func=cmd_generate)

    c = sub.add_parser("crossover", allow_abbrev=False,
                       help="which policy wins across prefix sharing and load")
    c.add_argument("--policies", default="least-loaded,radix-affinity-balanced,session-sticky",
                   help="comma-separated policy names (default: %(default)s)")
    c.add_argument("--sharing", default="0.1,0.3,0.5,0.7,0.9",
                   help="shared-prompt shares to try, each from 0 to below 1 "
                        "(default: %(default)s). The shared prompt grows with the share: at 0.9 "
                        "a prompt has about 8,000 tokens")
    c.add_argument("--rates", default="0.25,0.5,1,2",
                   help="loads to try, in new conversations per second (default: %(default)s)")
    c.add_argument("--replicas", type=_whole, default=4,
                   help="the one fleet size every cell runs on (default: %(default)s)")
    c.add_argument("--seeds", type=_whole, default=3,
                   help="runs of each cell, each with another seed (default: %(default)s)")
    c.add_argument("--sessions", type=_whole, default=150,
                   help="conversations in each generated trace (default: %(default)s)")
    c.add_argument("--profile", default=None, help=PROFILE_HELP)
    c.add_argument("--out", default=None, help="write the JSON to this file, not to the screen")
    c.set_defaults(func=cmd_crossover)

    p = sub.add_parser("profiles", allow_abbrev=False,
                       help="the measured profiles, and how far a setup is from them")
    p.add_argument("--gpu", default=None, help='as nvidia-smi names it, e.g. "Tesla T4"')
    p.add_argument("--model", default=None, help="the served model, e.g. Qwen/Qwen3-4B")
    p.add_argument("--engine-version", default=None, help="vLLM's version, e.g. 0.30.0")
    p.add_argument("--block-size", type=_whole, default=None, help="tokens in one cache block")
    p.add_argument("--max-num-seqs", type=_whole, default=None,
                   help="the engine's limit on requests in one batch")
    p.add_argument("--engine", default=None,
                   help="a running vLLM to read the model, version, block size and max_num_seqs "
                        "from; the GPU is not served over HTTP, so give --gpu as well")
    p.add_argument("--api-key", default=None,
                   help="the engine's API key, if it wants one (default: $VLLM_API_KEY)")
    p.set_defaults(func=cmd_profiles)

    cal = sub.add_parser(
        "calibrate", allow_abbrev=False,
        help="fit a timing profile to your running vLLM and check the cache model"
    )
    cal.add_argument("--engine", default="http://localhost:8000",
                     help="the vLLM server's address, with or without the /v1 of its API")
    cal.add_argument("--out", required=True, help="where to write the profile (.json)")
    cal.add_argument("--api-key", default=None,
                     help="the engine's API key, if it wants one (default: $VLLM_API_KEY)")
    cal.add_argument("--model", default=None, help="served model name (default: /v1/models)")
    cal.add_argument("--gpu", default=None, help="GPU name for the profile (default: nvidia-smi "
                     "when the engine is local)")
    cal.add_argument("--name", default=None, help="profile name (default: gpu-model-vllmVERSION)")
    cal.add_argument("--kv-blocks", type=_whole, default=None,
                     help="KV capacity in blocks, if the engine does not report it")
    cal.add_argument("--block-size", type=_whole, default=None,
                     help="tokens in one cache block, if the engine does not report it")
    cal.add_argument("--max-num-seqs", type=_whole, default=None,
                     help="the engine's batch limit, if the engine does not report it")
    cal.add_argument("--prefill-lengths", default="64,128,256,512,768,1024,1536,2048",
                     help="prompt lengths timed with nothing cached (default: %(default)s)")
    cal.add_argument("--prefill-cached", default="256,768,1280",
                     help="cached-prefix lengths: new tokens are timed after each (0 = none)")
    cal.add_argument("--prefill-new", default="64,256,704",
                     help="new-token counts timed after each cached prefix")
    cal.add_argument("--reps", type=_whole, default=3,
                     help="repeats of every timing cell; the profile keeps the fit of each")
    cal.add_argument("--decode-batches", default="1,2,4,8,16",
                     help="how many requests decode at once in each cell (default: %(default)s)")
    cal.add_argument("--decode-contexts", default="32,512,1024",
                     help="prompt lengths for the decode cells: they fit the context term")
    cal.add_argument("--decode-tokens", type=_whole, default=64,
                     help="tokens generated in each decode cell (at least 10)")
    cal.add_argument("--check-sessions", type=_whole, default=16,
                     help="conversations in the cache check (default: %(default)s)")
    cal.add_argument("--check-turns", type=_whole, default=3,
                     help="requests in each of them (default: %(default)s)")
    cal.add_argument("--max-error", type=_number, default=0.05,
                     help="largest relative hit-rate error that still counts as calibrated")
    cal.add_argument("--token-range", default="1000,30000",
                     help="token ids for the random prompts, LO,HI (must be valid for the model)")
    cal.add_argument("--seed", type=_whole, default=None,
                     help="seed of the random prompts (default: a new one each run, so that the "
                          "engine's cache cannot hold them from an earlier run)")
    cal.add_argument("--timeout", type=_number, default=600.0,
                     help="the most that one request may take, in seconds (default: %(default)s)")
    cal.set_defaults(func=cmd_calibrate)
    return parser


OUT_OF_MEMORY = {
    "generate": "error: this trace needs more memory than this machine has. Use fewer --sessions "
                "or --turns.",
    "calibrate": "error: this run needs more memory than this machine has.",
}
"""What to say when a command runs out of memory. The others keep a fleet's caches in memory."""


def _text_streams() -> None:
    """Make sure the report can be printed where the output's encoding is not UTF-8.

    The report has characters such as ≤ and ₹. Python on Windows encodes redirected output as
    cp1252, which has neither, and the whole run would end in a traceback. Output that goes to a
    file or a pipe is written as UTF-8. A terminal keeps its encoding, and a character it does
    not have is replaced.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if encoding in ("utf8", "") or not hasattr(stream, "reconfigure"):
            continue
        if stream.isatty():
            stream.reconfigure(errors="replace")
        else:
            stream.reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit:
        # --help and --version print, then exit. A reader that closed the pipe is found here.
        try:
            sys.stdout.flush()
        except BrokenPipeError:
            return _away_from_closed_pipe()
        raise
    _text_streams()
    try:
        code = int(args.func(args))
        sys.stdout.flush()  # a reader that closed the pipe is found here, not at exit
        return code
    except ConfigError as exc:
        raise SystemExit(f"error: {exc}") from None
    except KeyboardInterrupt:
        print("stopped.", file=sys.stderr)
        return 130
    except BrokenPipeError:
        return _away_from_closed_pipe()
    except MemoryError:
        raise SystemExit(OUT_OF_MEMORY.get(
            args.command,
            "error: this run needs more memory than this machine has. Each replica keeps its "
            "own cache, so use fewer replicas, a shorter trace or a profile with fewer KV "
            "blocks.")) from None


if __name__ == "__main__":
    raise SystemExit(main())
