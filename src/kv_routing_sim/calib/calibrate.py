"""`kvsim calibrate`: fit a timing profile to a live vLLM engine and check the cache model on it.

    kvsim calibrate --engine http://localhost:8000 --out configs/profiles/mine.json

Timings measured on one GPU do not transfer to another, so the command measures the engine it is
given: a vLLM V1 server with prefix caching, reached over HTTP using only the standard library. It
probes the engine, fits decode and prefill timings with `calib/fit.py`, and checks the cache
model's hit rate against the engine's prefix-cache counters.

Every prompt is random token ids from one seed. A run draws a new seed unless it is given one, so
that a second run does not send prompts the engine still holds in its cache: a prompt timed as
cold must be cold.
"""

from __future__ import annotations

import datetime
import http.client
import itertools
import json
import random
import re
import shutil
import statistics
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

from .. import __version__
from ..sim.cost_model import CostProfile
from ..sim.engine import run
from ..traces.hashing import chain_hashes
from ..traces.schema import NormalizedRequest
from .fit import fit_decode, fit_prefill

# Token ids for the random prompts. Below the special tokens of every common vocabulary (Qwen and
# Llama put theirs above 128,000) and above the byte and control range; --token-range overrides it.
DEFAULT_TOKEN_RANGE = (1_000, 30_000)
DEFAULT_PREFILL_LENGTHS = (64, 128, 256, 512, 768, 1024, 1536, 2048)
# Prefill after a cached prefix: c cached tokens, then n new ones.
DEFAULT_PREFILL_CACHED = (256, 768, 1280)
DEFAULT_PREFILL_NEW = (64, 256, 704)
DEFAULT_DECODE_BATCHES = (1, 2, 4, 8, 16)
DEFAULT_DECODE_CONTEXTS = (32, 512, 1024)  # prompt lengths for the decode cells: the context term
DECODE_SKIP_TOKENS = 8  # gaps are timed from this token on: past every prefill in the batch
MIN_DECODE_TOKENS = DECODE_SKIP_TOKENS + 2  # one gap after the skipped tokens


SAY_WAIT_AFTER_S = 15.0  # a wait for the engine to come to rest is said after this long
SAY_PROGRESS_EVERY_S = 30.0  # the timing stages say how far they are, this often
MIN_STEP_S = 1e-4
"""No engine generates the tokens of one answer faster than this apart. Tokens that arrive faster
were held back somewhere and passed on together."""
COALESCED_GAP = 0.1
"""A gap between two tokens is "none" when it is under this share of the request's mean gap."""
COALESCED_SHARE = 0.3
"""More than this share of such gaps in a typical request: the stream arrives in bursts."""
PREFILL_FIT_FLOOR = 0.5
"""The least R² of the prefill fit. On the T4 runs stored in this repository it was 0.96 to
0.999, and against a mock engine with timings of a few milliseconds it stays above 0.7. One
request that is seconds slower than the rest brings it near 0, and that is what this is for."""


class CalibrationError(RuntimeError):
    """A precondition failed; raised before any number is written."""


def metric(text: str, family: str, **labels: str) -> float | None:
    """Sum a metric family over the samples matching `labels`, or return None if there are none.

    prometheus_client appends `_total` to counters, so both spellings match.
    """
    lab = "".join(f'(?=[^}}]*{k}="{v}")' for k, v in labels.items())
    pat = re.compile(r"^" + re.escape(family) + r"(?:_total)?\{" + lab + r"[^}]*\}\s+(\S+)",
                     re.MULTILINE)
    try:
        vals = [float(x) for x in pat.findall(text)]
    except ValueError:
        raise CalibrationError(f"/metrics holds a value for {family} that is not a number. Is "
                               "this a vLLM server?") from None
    return sum(vals) if vals else None


_COUNTERS = {
    "queries": "vllm:prefix_cache_queries",
    "hits": "vllm:prefix_cache_hits",
    "preemptions": "vllm:num_preemptions",
}


def _counters(text: str) -> dict[str, float | None]:
    return {k: metric(text, fam) for k, fam in _COUNTERS.items()}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is refused, with the address it points to.

    Followed, a POST would arrive as a GET, and the API key would be sent to the address that the
    redirect names.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise CalibrationError(
            f"{req.full_url} answers with a redirect (HTTP {code}) to {newurl}. Give --engine "
            "the address that the engine itself answers at.")


def proxy_from_environment(base: str) -> str | None:
    """The proxy that requests to this address go through, or None. Without a user or password."""
    parts = urllib.parse.urlsplit(base)
    try:
        proxy = urllib.request.getproxies().get(parts.scheme)
        if not proxy or urllib.request.proxy_bypass(parts.hostname or ""):
            return None
    except (OSError, ValueError):
        return None
    return proxy.rsplit("@", 1)[-1]


class Engine:
    """A running vLLM server, reached over HTTP. Every call has a timeout and none retries."""

    def __init__(self, base: str, *, timeout_s: float = 600.0, poll_s: float = 0.5,
                 api_key: str | None = None) -> None:
        # The server's address, without the /v1 that an OpenAI client's base URL ends in:
        # /health and /metrics are served at the root.
        self.base = base.rstrip("/").removesuffix("/v1")
        self.timeout_s = timeout_s
        self.poll_s = poll_s  # between /metrics scrapes while waiting for the engine to settle
        self.api_key = api_key
        self._opener = urllib.request.build_opener(_NoRedirect)
        # Where a long wait is said, when the caller wants it said.
        self.log: Callable[[str], None] | None = None
        # Prompt tokens of every completion sent. The engine counts the same in its query counter,
        # so a counter that moved by more says that something else was sending requests.
        self.prompt_tokens_sent = 0

    def _headers(self, with_body: bool) -> dict[str, str]:
        headers = {"Content-Type": "application/json"} if with_body else {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def request(self, method: str, path: str, body: Any = None,
                timeout: float = 30.0) -> tuple[int, str]:
        data = None if body is None else json.dumps(body).encode()
        try:
            req = urllib.request.Request(self.base + path, data=data, method=method,
                                         headers=self._headers(data is not None))
            with self._opener.open(req, timeout=timeout) as resp:
                return resp.status, resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", "replace")
        except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError) as exc:
            # ValueError and InvalidURL: an address that is not one, such as a port of letters.
            raise CalibrationError(f"cannot reach the engine at {self.base}{path}: {exc}") from None

    def metrics(self) -> str:
        code, body = self.request("GET", "/metrics")
        if code != 200:
            raise CalibrationError(f"GET /metrics returned HTTP {code}")
        return body

    def stream(self, model: str, ids: list[int], max_tokens: int) -> dict[str, Any]:
        """Run one streamed completion and record its send time, chunk arrival times and usage.

        What went wrong is in the record's "error", and only a redirect is raised. A line of the
        stream that is not an object, such as a keep-alive, is passed over. The timeout is for
        the whole request: a stream that sends keep-alives and no token would never be idle.
        """
        body = {"model": model, "prompt": ids, "max_tokens": max_tokens, "temperature": 0.0,
                "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
        req = urllib.request.Request(self.base + "/v1/completions", data=json.dumps(body).encode(),
                                     headers=self._headers(True))
        self.prompt_tokens_sent += len(ids)
        rec: dict[str, Any] = {"t_send": time.perf_counter(), "t_first": None, "t_last": None,
                               "t_chunks": [], "usage": None, "error": None}
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                for raw in resp:
                    if time.perf_counter() - rec["t_send"] > self.timeout_s:
                        rec["error"] = (f"no answer within {self.timeout_s:g} s (--timeout), "
                                        "though the stream stayed open")
                        break
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    now = time.perf_counter()
                    obj = json.loads(data)
                    if not isinstance(obj, dict):
                        continue
                    if obj.get("error"):  # vLLM reports a failure inside the stream this way
                        rec["error"] = f"the engine answered with an error: {obj['error']!s:.200}"
                        break
                    if obj.get("choices"):
                        if rec["t_first"] is None:
                            rec["t_first"] = now
                        rec["t_last"] = now
                        rec["t_chunks"].append(now)
                    if isinstance(obj.get("usage"), dict):
                        rec["usage"] = obj["usage"]
        except urllib.error.HTTPError as exc:
            rec["error"] = f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}"
        except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
            # HTTPException: the stream ended before the response did (IncompleteRead).
            rec["error"] = repr(exc)
        return rec


def network_round_trip(engine: Engine, tries: int = 5) -> float:
    """The least time of a few `GET /health`: how long a request takes to reach the engine and
    come back, connection included, with almost no work by the engine. The least of a few never
    takes off more than the network costs."""
    times = []
    for _ in range(tries):
        start = time.perf_counter()
        code, _ = engine.request("GET", "/health")
        if code == 200:
            times.append(time.perf_counter() - start)
    return min(times, default=0.0)


def settled_metrics(engine: Engine, *, max_wait_s: float = 180.0) -> str:
    """Scrape /metrics once nothing is running or waiting and the counters have stopped moving.

    Stats reach /metrics a moment after the tokens they describe, so an early read under-counts.
    """
    t0, prev, said = time.monotonic(), None, False
    while True:
        text = engine.metrics()
        busy = ((metric(text, "vllm:num_requests_running") or 0)
                + (metric(text, "vllm:num_requests_waiting") or 0))
        now = _counters(text)
        if busy == 0 and now == prev:
            return text
        waited = time.monotonic() - t0
        if waited > max_wait_s:
            raise CalibrationError(
                f"the engine never settled within {max_wait_s:.0f} s: requests kept running or "
                "waiting, or its counters kept moving. Something else is sending requests to "
                "it, or more than one engine answers at this address, as behind a load "
                "balancer. Calibrate one idle engine, reached directly.")
        if waited > SAY_WAIT_AFTER_S and not said and engine.log is not None:
            engine.log("         waiting for the engine to come to rest: requests are running, "
                       f"or its counters keep moving (up to {max_wait_s:.0f} s)")
            said = True
        prev = now
        time.sleep(engine.poll_s)


def _delta(before: str, after: str, key: str) -> float:
    b, a = _counters(before)[key], _counters(after)[key]
    return (a or 0.0) - (b or 0.0)


@dataclass
class EngineInfo:
    base: str
    model: str
    version: str
    kv_cache_blocks: int
    block_size: int
    max_num_seqs: int
    max_model_len: int
    notes: list[str] = field(default_factory=list)
    # The fields above that the engine did not report, so that a default stands in for them.
    assumed: list[str] = field(default_factory=list)


def _json_object(body: str) -> dict[str, Any]:
    """The answer as a JSON object, or {} when it is anything else."""
    try:
        value = json.loads(body)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _section(config: dict[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name)
    return value if isinstance(value, dict) else {}


def _server_info(engine: Engine) -> dict[str, Any]:
    """GET /server_info (vLLM serves it with VLLM_SERVER_DEV_MODE=1). {} when it is not served."""
    for path in ("/server_info?config_format=json", "/server_info"):
        code, body = engine.request("GET", path, timeout=60)
        if code == 200:
            info = _json_object(body)
            cfg = info.get("vllm_config", info)
            return cfg if isinstance(cfg, dict) else {}
    return {}


def _as_int(value: Any) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _agree(given: int | None, reported: int | None, option: str, what: str) -> None:
    """Refuse an option that contradicts what the engine itself reports.

    The options exist for an engine that does not report a value. One that replaced the engine's
    own value would write a profile for another engine, and the check does not always notice: a
    wrong block size moves the total hit rate by less than the limit.
    """
    if given is not None and reported is not None and given != reported:
        raise CalibrationError(f"the engine reports {what} of {reported:,}, and {option} says "
                               f"{given:,}. Leave {option} out: it is for an engine that does "
                               "not report the value.")


def probe(engine: Engine, *, model: str | None = None, kv_blocks: int | None = None,
          block_size: int | None = None, max_num_seqs: int | None = None,
          need_capacity: bool = True) -> EngineInfo:
    """Read what the fit needs to know about the engine.

    A value passed in is used where the engine reports none, and refused where it contradicts
    the engine. The KV capacity comes from `vllm:cache_config_info` in /metrics, else
    `GET /server_info`, else `kv_blocks`, and is never estimated from memory arithmetic. With
    `need_capacity` false a missing capacity is recorded as 0, for a caller that does not use it.
    """
    code, _ = engine.request("GET", "/health")
    if code != 200:
        raise CalibrationError(f"the engine at {engine.base} is not healthy (GET /health: {code})")
    text = engine.metrics()
    if metric(text, "vllm:prefix_cache_queries") is None:
        raise CalibrationError(
            "no vllm:prefix_cache_queries in /metrics, so prefix caching is off or this is not a "
            "vLLM V1 engine. Start it with --enable-prefix-caching.")
    info_line = next((ln for ln in text.splitlines()
                      if ln.startswith("vllm:cache_config_info{")), "")
    labels = dict(re.findall(r'(\w+)="([^"]*)"', info_line))
    if labels.get("enable_prefix_caching", "").lower() == "false":
        raise CalibrationError("the engine reports enable_prefix_caching=False in /metrics. "
                               "Start it with --enable-prefix-caching.")
    notes: list[str] = []

    code, body = engine.request("GET", "/v1/models")
    if code in (401, 403):
        raise CalibrationError(
            f"GET /v1/models returned HTTP {code}: the engine did not take the API key. Check "
            "--api-key (or VLLM_API_KEY)." if engine.api_key else
            f"GET /v1/models returned HTTP {code}: the engine wants an API key. Give it with "
            "--api-key.")
    proxy = proxy_from_environment(engine.base)
    if proxy:
        notes.append(f"requests go through the proxy {proxy}, set in the environment. If the "
                     "engine can be reached without it, add its host to no_proxy: a proxy that "
                     "holds a stream back spoils the timings")
    listed_models = _json_object(body).get("data") if code == 200 else None
    models = [m for m in listed_models if isinstance(m, dict) and m.get("id")] \
        if isinstance(listed_models, list) else []
    if model is None:
        if not models:
            raise CalibrationError(f"GET /v1/models (HTTP {code}) listed no model; pass --model")
        model = str(models[0]["id"])
    listed = next((m for m in models if m.get("id") == model), {})

    code, body = engine.request("GET", "/version")
    version = str(_json_object(body).get("version", "unknown")) if code == 200 else "unknown"
    if version == "unknown":
        notes.append("GET /version gave no version; the profile records 'unknown'")

    server = _server_info(engine)
    cache_cfg = _section(server, "cache_config")
    sched_cfg = _section(server, "scheduler_config")
    model_cfg = _section(server, "model_config")

    candidates = (
        (_as_int(labels.get("num_gpu_blocks")), "vllm:cache_config_info in /metrics"),
        (_as_int(cache_cfg.get("num_gpu_blocks")), "GET /server_info"),
        (_as_int(cache_cfg.get("num_gpu_blocks_override")), "GET /server_info (the override)"),
    )
    reported, source = next(((v, src) for v, src in candidates if v), (None, ""))
    _agree(kv_blocks, reported, "--kv-blocks", "a KV cache")
    if reported is None and kv_blocks is not None:
        reported, source = kv_blocks, "--kv-blocks"
    if reported is None and need_capacity:
        raise CalibrationError(
            "could not read the engine's KV capacity from /metrics or /server_info. Pass "
            "--kv-blocks N: the engine's log says 'GPU KV cache size: T tokens', and N = T / block "
            "size. Never estimate it from memory arithmetic.")
    kv_blocks = reported or 0
    if reported is not None:
        notes.append(f"KV capacity: {kv_blocks:,} blocks, from {source}")

    assumed: list[str] = []
    reported_size = _as_int(labels.get("block_size")) or _as_int(cache_cfg.get("block_size"))
    _agree(block_size, reported_size, "--block-size", "blocks")
    block_size = block_size if reported_size is None else reported_size
    if block_size is None:
        block_size = 16
        assumed.append("block_size")
        notes.append("block size not reported by the engine; assumed 16 (vLLM's default on CUDA)")
    reported_seqs = _as_int(sched_cfg.get("max_num_seqs"))
    _agree(max_num_seqs, reported_seqs, "--max-num-seqs", "a batch limit")
    max_num_seqs = max_num_seqs if reported_seqs is None else reported_seqs
    if max_num_seqs is None:
        max_num_seqs = 256
        assumed.append("max_num_seqs")
        notes.append("max_num_seqs not reported by the engine; assumed 256 — pass --max-num-seqs")
    max_len = _as_int(listed.get("max_model_len")) or _as_int(model_cfg.get("max_model_len"))
    if max_len is None:
        max_len = 2048
        assumed.append("max_model_len")
        notes.append("max_model_len not reported; prompts kept under 2,048 tokens")
    return EngineInfo(engine.base, model, version, kv_blocks, block_size, max_num_seqs, max_len,
                      notes, assumed)


def ols(xs: list[float], ys: list[float]) -> dict[str, float]:
    """Fit a least-squares line and return its slope, intercept, point count and R^2.

    Raises:
        CalibrationError: If there are fewer than two distinct x values.
    """
    if len(set(xs)) < 2:
        raise CalibrationError(f"a line needs at least two distinct points, got {sorted(set(xs))}")
    slope, intercept = statistics.linear_regression(xs, ys)
    mean_y = statistics.fmean(ys)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    return {"slope": slope, "intercept": intercept, "n": len(xs),
            "r2": 1.0 - ss_res / ss_tot if ss_tot else 1.0}


def _prompt(rng: random.Random, n: int, token_range: tuple[int, int]) -> list[int]:
    return [rng.randrange(*token_range) for _ in range(n)]


def _check(rec: dict[str, Any], prompt_tokens: int, max_tokens: int) -> str | None:
    """Return why a response cannot be used, or None if it can."""
    u = rec["usage"] or {}
    if rec["error"]:
        return rec["error"]
    if rec["t_first"] is None:
        return "no token was streamed"
    if rec["usage"] is None:
        return ("the stream ended without its usage block: the engine stopped it early, or "
                "something between here and the engine removed it")
    if u.get("prompt_tokens") != prompt_tokens:
        return f"the engine counted {u.get('prompt_tokens')} prompt tokens, we sent {prompt_tokens}"
    if u.get("completion_tokens") != max_tokens:
        return f"{u.get('completion_tokens')} tokens came back, {max_tokens} were asked for"
    return None


class _Pace:
    """Say how far a timing stage is, at most once in `SAY_PROGRESS_EVERY_S`.

    On a GPU the stages take minutes, and the command printed nothing between their results.
    """

    def __init__(self, log: Callable[[str], None] | None, what: str, total: int) -> None:
        self.log, self.what, self.total = log, what, total
        self.done, self.last = 0, time.monotonic()

    def step(self) -> None:
        self.done += 1
        now = time.monotonic()
        if self.log is not None and self.done < self.total \
                and now - self.last >= SAY_PROGRESS_EVERY_S:
            self.log(f"         {self.what}: {self.done} of {self.total} timed")
            self.last = now


def measure_prefill(engine: Engine, info: EngineInfo, rng: random.Random, *,
                    lengths: tuple[int, ...], reps: int, token_range: tuple[int, int],
                    cached: tuple[int, ...] = (), new: tuple[int, ...] = (),
                    notes: list[str] | None = None,
                    cold_check: bool = False,
                    log: Callable[[str], None] | None = None,
                    network_s: float = 0.0) -> list[dict[str, float]]:
    """Measure TTFT from sequential prompts with one output token.

    Cold prompts of each length come first, then `new` tokens after each `cached` prefix, which a
    request of its own warms first. Agentic traffic is mostly a long cached prefix with few new
    tokens, which cold prompts never measure. The cached-token count is the engine's own report, or
    the warmed prefix when the engine gives none.

    A cold prompt that the engine reports as partly cached stops the run: its timing would be
    taken for the cost of computing every token. With `cold_check`, the first pass of cold prompts
    is also checked on the engine's hit counter, for an engine that reports no cached tokens per
    request.

    `network_s` is the time a request takes to reach the engine and come back (see
    `network_round_trip`). It is taken off every time to first token: on a remote engine it would
    otherwise be fitted as a fixed cost of the GPU.

    Returns:
        One dict per request with "rep", "prompt_tokens", "uncached_tokens" and "ttft_s".
    """
    cap = info.max_model_len - 8
    lengths = tuple(sorted({min(n, cap) for n in lengths if n > 0}))
    prefixes = tuple(sorted({c - c % info.block_size for c in cached if c >= info.block_size}))
    for _ in range(2):  # warm-up: first requests after start-up pay one-off costs
        why = _check(engine.stream(info.model, _prompt(rng, 32, token_range), 1), 32, 1)
        if why:
            raise CalibrationError(f"the first request to the engine failed: {why}")

    def timed(ids: list[int], assumed_cached: int, what: str, rep: int) -> dict[str, float]:
        rec = engine.stream(info.model, ids, 1)
        why = _check(rec, len(ids), 1)
        if why:
            raise CalibrationError(f"prefill request ({what}) failed: {why}")
        reported = ((rec["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        if reported and not assumed_cached:
            raise CalibrationError(_NOT_COLD.format(tokens=reported, what=what))
        if reported is None and assumed_cached and notes is not None and not notes:
            notes.append("the engine does not report per-request cached tokens "
                         "(--enable-prompt-tokens-details); each warmed prefix was assumed cached")
        hit = assumed_cached if reported is None else reported
        return {"rep": rep, "prompt_tokens": len(ids), "uncached_tokens": len(ids) - hit,
                "ttft_s": max(0.0, rec["t_first"] - rec["t_send"] - network_s)}

    points = []
    pairs = sum(1 for c in prefixes for n in new if n > 0 and c + n <= cap)
    pace = _Pace(log, "prefill requests", reps * (len(lengths) + pairs))
    for rep in range(reps):
        before = settled_metrics(engine) if cold_check and rep == 0 else None
        for n in lengths:
            points.append(timed(_prompt(rng, n, token_range), 0, f"{n} cold tokens", rep))
            pace.step()
        if before is not None:
            hits = _delta(before, settled_metrics(engine), "hits")
            if hits > 0:
                raise CalibrationError(_NOT_COLD.format(tokens=f"{hits:,.0f}",
                                                        what="the cold prompts"))
        for c in prefixes:
            for n in new:
                if n <= 0 or c + n > cap:
                    continue
                prefix = _prompt(rng, c, token_range)
                warm = engine.stream(info.model, prefix, 1)
                why = _check(warm, c, 1)
                if why:
                    raise CalibrationError(f"warming a {c}-token prefix failed: {why}")
                points.append(timed(prefix + _prompt(rng, n, token_range), c,
                                    f"{n} new tokens after {c} cached", rep))
                pace.step()
    return points


_NOT_COLD = (
    "the engine found {tokens} cached tokens for {what}, which are random and were never sent in "
    "this run. Either its cache holds them from an earlier run with the same --seed, or "
    "something else is sending requests to it. A prompt timed as cold must be cold: run again "
    "without --seed (a new seed is drawn), or restart the engine, and keep other traffic away."
)


def decode_cells(info: EngineInfo, batches: tuple[int, ...], contexts: tuple[int, ...],
                 output_tokens: int) -> list[tuple[int, int]]:
    """The (context, batch) cells that `measure_decode` will run on this engine, in its order.

    A context is cut to what the model takes, a batch to the engine's limit, and a cell that
    would fill more than four fifths of the cache is left out: it would preempt, and a preempted
    cell times recomputation.
    """
    budget = int(0.8 * info.kv_cache_blocks)
    cells = []
    for L in sorted({min(x, info.max_model_len - output_tokens - 1) for x in contexts if x > 0}):
        per = -(-(L + output_tokens) // info.block_size)
        cells += [(L, b) for b in sorted({x for x in batches if 1 <= x <= info.max_num_seqs})
                  if L > 0 and b * per <= budget]
    return cells


def _together(recs: list[dict[str, Any]]) -> int:
    """How many requests of a cell had their first token before any of them had its last."""
    first_end = min(r["t_chunks"][-1] for r in recs)
    return sum(r["t_first"] <= first_end for r in recs)


def _common_steps(recs: list[dict[str, Any]], skip: int) -> list[float]:
    """Each request's mean step while every request of the cell decodes, where it has one.

    The engine may read the prompts of a cell over several steps, when its limit on prompt
    tokens per step is below the cell's tokens. Those steps prefill too and are longer, so a
    request is timed only from the moment the last request of the cell had its first token, to
    the moment the first one had its last. A request is never timed before its token `skip`. On
    an engine that starts every request of the cell in its first steps this is the request's
    whole answer from token `skip` on. Half of the request's shortest gap is the slack that
    keeps the tokens of the step in which the first request ends, which reach this machine
    microseconds apart. The shortest gap, not a typical one: while prompts are still read the
    steps are long, and half of such a step would take in steps after the first request has
    ended, which run a smaller batch.
    """
    all_started = max(r["t_first"] for r in recs)
    first_done = min(r["t_chunks"][-1] for r in recs)
    steps: list[float] = []
    if all_started >= first_done:
        return steps
    for r in recs:
        chunks = r["t_chunks"]
        slack = min((b - a for a, b in itertools.pairwise(chunks)), default=0.0) / 2
        start = max(skip, next((k for k, t in enumerate(chunks) if t >= all_started),
                               len(chunks)))
        end = max((k for k, t in enumerate(chunks) if t <= first_done + slack), default=-1)
        if end > start:
            steps.append((chunks[end] - chunks[start]) / (end - start))
    return steps


def _coalesced(chunks: list[float], skip: int) -> float:
    """The share of the timed gaps of one request that are almost no gap at all.

    Tokens leave an engine one step apart. Where a proxy holds the stream back and passes it on
    a buffer at a time, most tokens arrive in the same instant as the one before.
    """
    gaps = [b - a for a, b in zip(chunks[skip:], chunks[skip + 1:], strict=False)]
    mean = sum(gaps) / len(gaps)
    return sum(g < COALESCED_GAP * mean for g in gaps) / len(gaps) if mean > 0 else 1.0


def measure_decode(engine: Engine, info: EngineInfo, rng: random.Random, *,
                   batches: tuple[int, ...], contexts: tuple[int, ...], output_tokens: int,
                   token_range: tuple[int, int], skip: int = DECODE_SKIP_TOKENS,
                   reps: int = 1,
                   log: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    """Measure the decode step time for each context length and batch size that fits the cache.

    A cell is b concurrent requests of L random tokens. A request's step is its mean gap from token
    `skip` on, and a cell's step the median over its requests; a cell that preempted is marked
    invalid. The whole set is measured `reps` times, one full pass after another, so a slow drift of
    the engine shows as a difference between repeats rather than hiding inside one cell.

    A request that fails stops the run with its reason, as in the prefill stage. Going on would
    wait a full timeout in every later cell of an engine that has stopped answering, and a
    repeat that lost cells would be fitted as if it were whole. A cell whose requests did not
    run together stops the run too: its step would be that of a smaller batch.
    """
    rows = []
    cells = decode_cells(info, batches, contexts, output_tokens)
    pace = _Pace(log, "decode cells", reps * len(cells))
    for rep in range(reps):
        for L, b in cells:
            # A cell whose requests did not run together is measured once more: one connection
            # that was made late does this too, and that does not happen twice.
            for attempt in (1, 2):
                before = settled_metrics(engine)
                prompts = [_prompt(rng, L, token_range) for _ in range(b)]
                try:
                    with ThreadPoolExecutor(max_workers=b) as pool:
                        recs = list(pool.map(
                            lambda ids: engine.stream(info.model, ids, output_tokens), prompts))
                except CalibrationError:  # a request's own refusal, such as a redirect
                    raise
                except RuntimeError as exc:  # "can't start new thread": too little memory
                    raise CalibrationError(
                        f"could not start the {b} requests of a decode cell at once ({exc}). "
                        "Use smaller --decode-batches, or run where more memory is free."
                    ) from None
                for r in recs:
                    why = _check(r, L, output_tokens)
                    if why is None and len(r["t_chunks"]) != output_tokens:
                        why = (f"{output_tokens} tokens came in {len(r['t_chunks'])} pieces of "
                               "the stream, so the time between two tokens cannot be read from "
                               "it")
                    if why:
                        raise CalibrationError(f"decode request ({b} at once, {L} prompt "
                                               f"tokens) failed: {why}")
                if _common_steps(recs, skip):
                    break
                # A stream that was held back looks the same: each answer arrives at its end, so
                # one "starts" after another has "ended". That is said as what it is.
                held_back = stream_held_back([_stream_facts(recs, skip)])
                if held_back:
                    raise CalibrationError(_HELD_BACK.format(sign=held_back))
                if attempt == 2:
                    raise CalibrationError(
                        f"decode cell ({b} at once, {L} prompt tokens): its {b} requests never "
                        "decoded all at the same time, in two tries. "
                        f"{_together(recs)} of them had their first token before any had its "
                        "last. There are three causes, and this command cannot tell them apart. "
                        "The engine reads the prompts over several steps, because its limit on "
                        "prompt tokens in one step (max_num_batched_tokens) is below the cell's "
                        f"{b * L:,}: then give more --decode-tokens, or smaller --decode-contexts "
                        "or --decode-batches. Or its limit on requests in a batch (max_num_seqs) "
                        f"is below {b}: then pass --max-num-seqs with the engine's own value. Or "
                        "a limit on connections stands in front of the engine.")
            preemptions = _delta(before, settled_metrics(engine), "preemptions")
            rows.append({
                "rep": rep, "batch": b, "context": L,
                **_stream_facts(recs, skip),
                "requests_ok": len(recs), "preemptions": preemptions,
                # A cell that preempted timed recomputation, not decode steps.
                "valid": preemptions == 0,
            })
            pace.step()
    return rows


def _stream_facts(recs: list[dict[str, Any]], skip: int) -> dict[str, Any]:
    """A cell's decode step, and the two figures that show a stream that was held back.

    The step is the median over the requests that were timed (see `_common_steps`). The fit
    takes every request at the mean position of tokens `skip` to the last: where the timed span
    is shorter, the context is off by a few tokens.
    """
    steps = _common_steps(recs, skip)
    # How much of a request's time lies between its first and its last token. A stream that
    # something holds back and passes on in one piece has almost none there.
    shares = [(r["t_chunks"][-1] - r["t_chunks"][0])
              / max(r["t_chunks"][-1] - r["t_send"], 1e-12) for r in recs]
    return {"step_s": statistics.median(steps) if steps else None,
            "requests_timed": len(steps),
            "token_time_share": round(statistics.median(shares), 6),
            "coalesced_gap_share": round(statistics.median(
                _coalesced(r["t_chunks"], skip) for r in recs), 4)}


def fit(prefill: list[dict[str, float]], decode: list[dict[str, Any]], *,
        output_tokens: int, skip: int = DECODE_SKIP_TOKENS) -> dict[str, Any]:
    """Fit the context-aware model of calib/fit.py: decode on the valid cells, then prefill.

    One fitted decode step is subtracted from each TTFT first, because the simulator emits the first
    token at the end of the step that prefills.
    """
    ok = [r for r in decode if r["valid"]]
    if len({(r["batch"], r["context"]) for r in ok}) < 3:
        raise CalibrationError(f"fewer than three usable decode cells ({len(ok)}): no decode fit")
    dec = fit_decode(ok, (skip + output_tokens) / 2.0)
    pre = fit_prefill([{"cached_tokens": p["prompt_tokens"] - p["uncached_tokens"],
                        "uncached_tokens": p["uncached_tokens"], "ttft_s": p["ttft_s"]}
                       for p in prefill], dec)
    notes = []
    if not dec["per_ctx_token_s"] and not pre["attn_s"]:
        notes.append("both context terms fitted to 0: on this engine cost did not grow with "
                     "context over the lengths measured")
    return {"prefill_base_s": pre["base_s"], "prefill_per_token_s": pre["per_token_s"],
            "prefill_attn_s": pre["attn_s"], "decode_base_s": dec["base_s"],
            "decode_per_seq_s": dec["per_seq_s"], "decode_per_ctx_token_s": dec["per_ctx_token_s"],
            "prefill_fit": pre, "decode_fit": dec, "notes": notes}


COEFFICIENTS = ("prefill_base_s", "prefill_per_token_s", "prefill_attn_s", "decode_base_s",
                "decode_per_seq_s", "decode_per_ctx_token_s")


def fit_replicates(prefill: list[dict[str, float]], decode: list[dict[str, Any]], *,
                   output_tokens: int, skip: int = DECODE_SKIP_TOKENS) -> list[dict[str, Any]]:
    """Fit each repeat's measurements alone, to show how much the coefficients move between runs.

    `kvsim replay` re-runs its sizing on each fit and shows the range of replica counts: a floor on
    the uncertainty, not a confidence interval. A repeat with too few usable decode cells is left
    out, and fewer than two fits give an empty list.
    """
    reps = sorted({p.get("rep", 0) for p in prefill} | {r.get("rep", 0) for r in decode})
    if len(reps) < 2:
        return []
    out = []
    for rep in reps:
        try:
            f = fit([p for p in prefill if p.get("rep", 0) == rep],
                    [r for r in decode if r.get("rep", 0) == rep],
                    output_tokens=output_tokens, skip=skip)
        except CalibrationError:
            continue
        out.append({"rep": rep, **{k: f[k] for k in COEFFICIENTS},
                    "decode_cells": f["decode_fit"]["points"],
                    "prefill_points": f["prefill_fit"]["points"]})
    return out if len(out) >= 2 else []


def check_workload(rng: random.Random, sessions: int, turns: int,
                   token_range: tuple[int, int]) -> list[tuple[str, list[int]]]:
    """Build sessions that share one system prompt, each re-sending its own growing history.

    No length is a multiple of 16, so the partial-block rule is exercised, and the shared prompt
    (150 tokens) ends mid-block at block sizes 16 and 32, so a wrong block size changes every
    session's first hit.
    """
    shared = _prompt(rng, 150, token_range)
    out = []
    for s in range(sessions):
        history = shared + _prompt(rng, 45, token_range)
        for _t in range(turns):
            history = history + _prompt(rng, 27, token_range)  # the user's turn
            out.append((f"s{s}", list(history)))
            history = history + _prompt(rng, 38, token_range)  # the assistant's reply, as text
    return out


def predict_check(work: list[tuple[str, list[int]]], profile: CostProfile):
    """Simulate the check workload on one replica with the block-pool model.

    Requests are 1,000 simulated seconds apart, far longer than any takes, so they run one at a
    time, as they are sent to the engine.
    """
    trace = [NormalizedRequest(f"c{i}", i * 1000.0, chain_hashes(ids, profile.block_size), len(ids),
                               1, sid) for i, (sid, ids) in enumerate(work)]
    return run(trace, policy="round-robin", n_replicas=1, profile=profile, cache_model="vllm",
               record_per_request=True)


def check_fits_cache(work: list[tuple[str, list[int]]], info: EngineInfo) -> None:
    """Refuse a check workload that needs more than half the engine's cache.

    Above that the check would evict its own blocks, and it is meant to test the rules without
    eviction. `calibrate` calls this before any timing, so that a small cache is refused in the
    first second and not after minutes of measurements.
    """
    blocks = len({h for _, ids in work for h in chain_hashes(ids, info.block_size)}) + len(work)
    if blocks > info.kv_cache_blocks // 2:
        raise CalibrationError(
            f"the check needs ~{blocks:,} blocks, more than half this engine's cache "
            f"({info.kv_cache_blocks:,}); pass fewer --check-sessions")
    longest = max(len(ids) for _, ids in work)
    if longest + 1 > info.max_model_len:
        raise CalibrationError(
            f"the check's longest prompt has {longest:,} tokens, and the model takes "
            f"{info.max_model_len:,} with the answer; pass fewer --check-turns")


def check_cache_model(engine: Engine, info: EngineInfo, profile: CostProfile,
                      rng: random.Random, *, sessions: int, turns: int,
                      token_range: tuple[int, int]) -> dict[str, Any]:
    """Compare the engine's prefix-cache counters over a sequential workload with the simulator's.

    The workload fits in the cache, so this checks units, block size, the partial-block rule and
    prefix matching on the engine, but not eviction under pressure.
    """
    work = check_workload(rng, sessions, turns, token_range)
    check_fits_cache(work, info)
    # A cold cache if the engine allows it (vLLM serves the reset with VLLM_SERVER_DEV_MODE=1).
    # Without one the check still holds: it fits in half the cache and uses fresh random prompts,
    # so older blocks are evicted before any of its own.
    code, body = engine.request("POST", "/reset_prefix_cache", timeout=60)
    try:
        reset = code == 200 and json.loads(body or "{}").get("success", True) is True
    except (ValueError, AttributeError):
        reset = False
    before = settled_metrics(engine)
    measured_cached = {}
    for i, (_sid, ids) in enumerate(work):
        rec = engine.stream(info.model, ids, 1)
        why = _check(rec, len(ids), 1)
        if why:
            raise CalibrationError(f"check request {i} failed: {why}")
        details = (rec["usage"] or {}).get("prompt_tokens_details") or {}
        measured_cached[f"c{i}"] = details.get("cached_tokens")
        if i == 0:
            # The first prompt is random and new. An engine that finds part of it in its cache
            # still holds the prompts of an earlier run with the same seed, and every count of
            # this check would be off for that reason and no other.
            found = details.get("cached_tokens")
            if found is None:
                found = _delta(before, settled_metrics(engine), "hits")
            if found:
                raise CalibrationError(_NOT_COLD.format(tokens=f"{found:,.0f}",
                                                        what="the first prompt of the check"))
    after = settled_metrics(engine)
    queries, hits = _delta(before, after, "queries"), _delta(before, after, "hits")
    if queries <= 0:
        raise CalibrationError("the check moved no prefix-cache query counter")

    sim = predict_check(work, profile)
    measured, predicted = hits / queries, sim.hit_rate
    compared = {k: v for k, v in measured_cached.items() if v is not None}
    differ = sorted((k for k, v in compared.items() if sim.per_request[k]["cached_tokens"] != v),
                    key=lambda k: int(k[1:]))
    return {
        "requests": len(work),
        "sessions": sessions,
        "turns": turns,
        "prompt_tokens_sent": sum(len(ids) for _, ids in work),
        "prefix_cache_reset": bool(reset),
        "measured": {"queries": queries, "hits": hits, "hit_rate": measured},
        "predicted": {"queries": sim.cache_queries, "hits": sim.cache_hits,
                      "hit_rate": predicted},
        "relative_error": abs(measured - predicted) / measured if measured else None,
        "cached_tokens_compared": len(compared),
        "cached_tokens_equal": len(compared) - len(differ),
        "requests_that_differ": [
            {"request": k, "engine": compared[k], "model": sim.per_request[k]["cached_tokens"]}
            for k in differ[:10]
        ],
    }


def _local_gpu(base: str) -> str:
    """Return the GPU name from nvidia-smi when the engine runs on this machine, else ''."""
    host = urllib.parse.urlparse(base).hostname or ""
    if host not in ("localhost", "127.0.0.1", "::1") or not shutil.which("nvidia-smi"):
        return ""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.strip().splitlines()[0].strip() if out.strip() else ""


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", s.lower()).strip("-") or "unknown"


STREAMED_SHARE = 0.01
"""A streamed answer spends more of its time than this between its first and its last token."""


_HELD_BACK = (
    "the tokens of the answers did not arrive one by one: {sign}. Something between this "
    "machine and the engine holds the stream back and passes it on in pieces, as a proxy that "
    "buffers does. The time between tokens cannot be measured through it. Run the command "
    "where it reaches the engine directly."
)


def stream_held_back(decode: list[dict[str, Any]]) -> str | None:
    """Say how the decode cells show a stream that was held back, or None if they do not.

    Three signs, each of the typical cell: almost none of a request's time lies between its
    first and its last token (the answer came in one piece), the tokens are closer together
    than any engine generates them (the same, on a fast engine), or most tokens arrive in the
    same instant as the one before (the answer came a buffer at a time). A profile fitted from
    such a stream has a decode step that is too short, by any factor.
    """
    def typical(key: str) -> float | None:
        values = [r[key] for r in decode if r.get(key) is not None]
        return statistics.median(values) if values else None

    share, step, joined = (typical("token_time_share"), typical("step_s"),
                           typical("coalesced_gap_share"))
    if share is not None and share < STREAMED_SHARE:
        return ("less than a hundredth of a request's time lies between its first and its last "
                "token")
    if step is not None and step < MIN_STEP_S:
        return (f"they came {step * 1e6:.0f} microseconds apart, which is faster than an "
                "engine generates them")
    if joined is not None and joined > COALESCED_SHARE:
        return (f"in a typical request {joined:.0%} of them came in the same instant as the "
                "token before")
    return None

MIN_TOKEN_IDS = 1000
"""Random prompts must differ. A range of fewer ids makes prompts that share their blocks."""


def check_plan(info: EngineInfo, *, prefill_lengths: tuple[int, ...],
               decode_batches: tuple[int, ...], decode_contexts: tuple[int, ...],
               decode_tokens: int) -> None:
    """Refuse a plan that cannot give a fit on this engine, before any request is timed.

    The prefill cost is fitted from prompts of different lengths. The decode cost has three
    parts, so it needs cells that differ in batch size and in context length. What the options
    ask for is cut to the model's context, the engine's batch limit and the cache, so the test
    is on what is left. Without it the run would end after minutes of timing, or would write a
    coefficient of exactly 0 for a part that was never varied.
    """
    cap = info.max_model_len - 8
    lengths = sorted({min(n, cap) for n in prefill_lengths if n > 0})
    if len(lengths) < 2:
        raise CalibrationError(
            f"the prefill cost is fitted from prompts of different lengths, and this plan has "
            f"one ({lengths}), once the model's {info.max_model_len:,} tokens are the limit. "
            "Give at least two --prefill-lengths.")
    if decode_tokens + 16 > info.max_model_len:
        raise CalibrationError(
            f"--decode-tokens {decode_tokens:,} leaves no room for a prompt in the model's "
            f"{info.max_model_len:,} tokens.")
    cells = decode_cells(info, decode_batches, decode_contexts, decode_tokens)
    batches, contexts = sorted({b for _, b in cells}), sorted({L for L, _ in cells})
    if len(cells) < 3 or len(batches) < 2 or len(contexts) < 2:
        raise CalibrationError(
            "the decode cost is fitted from cells that differ in batch size and in context "
            f"length: at least three cells, with two batch sizes and two contexts. On this "
            f"engine the plan leaves {len(cells)} (batch sizes {batches}, contexts {contexts}), "
            f"within its batch limit of {info.max_num_seqs:,} and four fifths of its "
            f"{info.kv_cache_blocks:,} blocks. Give more --decode-batches or --decode-contexts.")


def calibrate(engine: Engine, *, model: str | None = None, gpu: str | None = None,
              name: str | None = None, kv_blocks: int | None = None,
              block_size: int | None = None, max_num_seqs: int | None = None,
              prefill_lengths: tuple[int, ...] = DEFAULT_PREFILL_LENGTHS, reps: int = 3,
              prefill_cached: tuple[int, ...] = DEFAULT_PREFILL_CACHED,
              prefill_new: tuple[int, ...] = DEFAULT_PREFILL_NEW,
              decode_batches: tuple[int, ...] = DEFAULT_DECODE_BATCHES,
              decode_contexts: tuple[int, ...] = DEFAULT_DECODE_CONTEXTS,
              decode_tokens: int = 64, check_sessions: int = 16, check_turns: int = 3,
              max_error: float = 0.05, seed: int | None = None,
              token_range: tuple[int, int] = DEFAULT_TOKEN_RANGE,
              log=print) -> tuple[dict[str, Any], bool]:
    """Probe the engine, fit the timing profile and check the cache model.

    The default prompt lengths reach 2,048 tokens and decode contexts 1,024; timings for longer
    traffic are extrapolated. The profile is marked calibrated only if the hit-rate error is within
    `max_error` and every per-request cached-token count the engine reports matches the model.

    Args:
        seed: The seed of every random prompt. None draws a new one, which the profile records.
            Give a seed only to send the prompts of an earlier run again, to an engine whose
            cache no longer holds them.

    Returns:
        The profile as a JSON-ready dict, and whether it is calibrated.
    """
    if decode_tokens < MIN_DECODE_TOKENS:
        raise CalibrationError(
            f"decode_tokens must be at least {MIN_DECODE_TOKENS}: the first {DECODE_SKIP_TOKENS} "
            "tokens are left out of the timing, and it measures between tokens")
    if token_range[1] - token_range[0] < MIN_TOKEN_IDS:
        raise CalibrationError(
            f"the token range must span at least {MIN_TOKEN_IDS:,} ids, so that two random "
            f"prompts do not share their blocks; got {token_range[0]:,} to {token_range[1]:,}")
    drawn = seed is None
    if seed is None:
        seed = random.SystemRandom().randrange(2**32)
    rng = random.Random(seed)
    info = probe(engine, model=model, kv_blocks=kv_blocks, block_size=block_size,
                 max_num_seqs=max_num_seqs)
    # Before any timing: the measurements take minutes, and these need none of them.
    check_fits_cache(check_workload(random.Random(f"check-{seed}"), check_sessions, check_turns,
                                    token_range), info)
    check_plan(info, prefill_lengths=prefill_lengths, decode_batches=decode_batches,
               decode_contexts=decode_contexts, decode_tokens=decode_tokens)
    own_gpu = "" if gpu else _local_gpu(engine.base)
    gpu = gpu or own_gpu or "unknown"
    log(f"engine   {info.base} · vLLM {info.version} · {info.model} · GPU {gpu}")
    for note in info.notes:
        log(f"         {note}")
    if own_gpu:
        # A tunnel or a forwarded port makes a remote engine look local.
        log("         the GPU's name is this machine's, from nvidia-smi; pass --gpu if the engine "
            "runs on another machine")
    log(f"seed     {seed}" + (" (drawn for this run)" if drawn else ""))

    engine.log = log
    network_s = network_round_trip(engine)
    log(f"network  {network_s * 1e3:.1f} ms for a request to reach the engine and come back "
        "(the least of 5), taken off every time to first token")
    prefill_notes: list[str] = []
    at_rest, sent_before = settled_metrics(engine), engine.prompt_tokens_sent
    prefill = measure_prefill(engine, info, rng, lengths=prefill_lengths, reps=reps,
                              token_range=token_range, cached=prefill_cached, new=prefill_new,
                              notes=prefill_notes, cold_check=True, log=log, network_s=network_s)
    decode = measure_decode(engine, info, rng, batches=decode_batches, contexts=decode_contexts,
                            output_tokens=decode_tokens, token_range=token_range, reps=reps,
                            log=log)
    held_back = stream_held_back(decode)
    if held_back:
        raise CalibrationError(_HELD_BACK.format(sign=held_back))
    # The engine counts every prompt token it is asked for. The check below compares that count
    # for its own requests, and this one does it for the timing: other traffic that stops
    # before the check has still been in every timing. A run that preempted can count a prompt
    # twice, so there only too few is a sign.
    counted = _delta(at_rest, settled_metrics(engine), "queries")
    sent = engine.prompt_tokens_sent - sent_before
    preempted = any(r.get("preemptions") for r in decode)
    if counted > sent and not preempted:
        raise CalibrationError(
            f"the engine counted {counted:,.0f} prompt tokens during the timing, and this "
            f"command sent {sent:,}. Something else is sending requests to it, or its /metrics "
            "is not its own count of this moment, so the timings are not known to be of this "
            "engine alone. Calibrate an idle engine, reached directly.")
    if counted <= 0 < sent:
        raise CalibrationError(
            "the engine's prefix-cache query counter did not move during the timing, though "
            f"this command sent {sent:,} prompt tokens. Prefix caching is off on it, or its "
            "/metrics is not this engine's own. Start it with --enable-prefix-caching, and "
            "reach it directly.")
    if counted < sent:
        raise CalibrationError(
            f"the engine counted {counted:,.0f} prompt tokens during the timing, and this "
            f"command sent {sent:,}. Some requests were answered by an engine whose /metrics "
            "this command does not read: more than one engine answers at this address, as "
            "behind a load balancer. Calibrate one engine, reached directly.")
    f = fit(prefill, decode, output_tokens=decode_tokens)
    if not f["prefill_per_token_s"] and not f["prefill_attn_s"]:
        raise CalibrationError(
            "the time to first token did not grow with the number of new prompt tokens, so no "
            "prefill cost can be fitted. Either the prompt lengths are too close together for a "
            "difference to show on this engine (give a wider --prefill-lengths), or the engine "
            "found the prompts in its cache, or a request was far slower than the others.")
    if f["prefill_fit"]["r2"] < PREFILL_FIT_FLOOR:
        raise CalibrationError(
            "the time to first token does not follow the number of new prompt tokens: the fit "
            f"explains {f['prefill_fit']['r2']:.0%} of it, and a prefill cost fitted from that "
            "is not the engine's. One request that was far slower than the others does this, "
            "and so does other work on the GPU. Run the command again on an engine at rest.")
    replicates = fit_replicates(prefill, decode, output_tokens=decode_tokens)
    cells = [r for r in decode if r["valid"]]
    log(f"decode   {f['decode_base_s'] * 1e3:.1f} ms + {f['decode_per_seq_s'] * 1e3:.2f} ms × "
        f"batch + {f['decode_per_ctx_token_s'] * 1e6:.2f} ms per 1K context tokens  (R² "
        f"{f['decode_fit']['r2']:.2f}, {len(cells)} measurements of "
        f"{len({(r['batch'], r['context']) for r in cells})} cells: contexts "
        f"{' '.join(str(c) for c in sorted({r['context'] for r in cells}))})")
    log(f"prefill  {f['prefill_per_token_s'] * 1e3:.3f} ms per new token + "
        f"{f['prefill_attn_s'] * 1e6:.3f} ms per new token per 1K attended + "
        f"{f['prefill_base_s'] * 1e3:.1f} ms  (R² {f['prefill_fit']['r2']:.2f}, "
        f"{len(prefill)} requests, "
        f"{sum(1 for q in prefill if q['uncached_tokens'] < q['prompt_tokens'])} after a cached "
        "prefix)")
    if replicates:
        def span(key: str, scale: float, digits: int) -> str:
            vals = [r[key] * scale for r in replicates]
            return f"{min(vals):.{digits}f}–{max(vals):.{digits}f}"

        log(f"repeats  the same fit on each of the {len(replicates)} repeats alone: decode "
            f"{span('decode_base_s', 1e3, 1)} ms + {span('decode_per_seq_s', 1e3, 2)} × batch + "
            f"{span('decode_per_ctx_token_s', 1e6, 2)} per 1K context; prefill "
            f"{span('prefill_per_token_s', 1e3, 3)} per token + "
            f"{span('prefill_attn_s', 1e6, 3)} per 1K attended")
    f["notes"] = [*prefill_notes, *f["notes"]]
    for note in f["notes"]:
        log(f"         {note}")

    profile = CostProfile(
        name=name or f"{_slug(gpu)}-{_slug(info.model.split('/')[-1])}-vllm{_slug(info.version)}",
        prefill_base_s=f["prefill_base_s"],
        prefill_per_token_s=f["prefill_per_token_s"],
        decode_base_s=f["decode_base_s"],
        decode_per_seq_s=f["decode_per_seq_s"],
        prefill_attn_s=f["prefill_attn_s"],
        decode_per_ctx_token_s=f["decode_per_ctx_token_s"],
        kv_cache_blocks=info.kv_cache_blocks,
        block_size=info.block_size,
        max_num_seqs=info.max_num_seqs,
        gpu=gpu,
        model=info.model,
        engine_version=info.version,
        calibrated=False,
    )
    # The check has its own random stream, so its prompts depend only on the seed, not on how many
    # timing requests came first, and its expected hit rate can be computed in advance.
    check = check_cache_model(engine, info, profile, random.Random(f"check-{seed}"),
                              sessions=check_sessions, turns=check_turns, token_range=token_range)
    err = check["relative_error"]
    n_cmp, n_eq = check["cached_tokens_compared"], check["cached_tokens_equal"]
    counted, sent = check["measured"]["queries"], check["prompt_tokens_sent"]
    if counted > sent:
        # The engine counts every prompt token it is asked for. More than this command sent in
        # the check means other requests, and they were there during the timing too.
        raise CalibrationError(
            f"the engine counted {counted:,.0f} prompt tokens during the check, and this command "
            f"sent {sent:,}. Something else is sending requests to it, or its /metrics is not "
            "its own count of this moment, so neither the check nor the timings before it can "
            "be relied on. Calibrate an idle engine, reached directly.")
    # On a sequential workload that fits in the cache the model should be exact, so one request
    # whose cached tokens differ means a rule differs on this engine, even when the total error
    # is small (a wrong block size moves it by only a few percent). An engine that does not
    # report cached tokens for each request gives only the total, and then the total must be
    # exact: within `max_error` is not enough to tell a wrong block size.
    exact_total = check["measured"]["hits"] == check["predicted"]["hits"]
    every_request = n_cmp == check["requests"]
    ok = (err is not None and err <= max_error and n_eq == n_cmp
          and (every_request or exact_total))
    check["total_exact"] = exact_total
    # With no hit on the engine there is no relative error to show.
    error = "not defined (no hit on the engine)" if err is None else f"{err:.2%}"
    log(f"check    hit rate: engine {check['measured']['hit_rate']:.4f}, model "
        f"{check['predicted']['hit_rate']:.4f}, error {error} over {check['requests']} requests")
    if check["prefix_cache_reset"]:
        log("         the engine's prefix cache was emptied before the check "
            "(POST /reset_prefix_cache)")
    if n_cmp:
        log(f"         per-request cached tokens: {n_eq} of {n_cmp} equal")
    else:
        log("         the engine does not report per-request cached tokens; start it with "
            "--enable-prompt-tokens-details to check every request, not only the total")

    out = asdict(profile)
    out["calibrated"] = ok
    out["calibration_error"] = None if err is None else round(err, 6)
    out = {
        "_what": (f"Fitted by `kvsim calibrate` against {info.base}. Timings are figures for "
                  f"{gpu} serving {info.model} on vLLM {info.version}; the capacity is what that "
                  "engine allocated."),
        "_source": {
            "tool": f"kvsim calibrate (kv-routing-sim {__version__})",
            "date_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "engine": asdict(info),
            "seed": seed,
            "max_error": max_error,
            "network_round_trip_s": network_s,
            "prefill_fit": f["prefill_fit"],
            "decode_fit": f["decode_fit"],
            "decode_cells": decode,
            "prefill_points": prefill,
            # The fit on each repeat alone; `kvsim replay` sizes on each and shows the range.
            "replicates": replicates,
            "check": check,
            "notes": f["notes"],
        },
        **out,
    }
    return out, ok
