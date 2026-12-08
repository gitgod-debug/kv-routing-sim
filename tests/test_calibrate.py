"""Tests for `kvsim calibrate` against the repository's mock vLLM, whose true timings are known.

The mock (scripts/phase3_dryrun.py) is an HTTP server that schedules requests in real time with the
simulator's vLLM model and a known profile: prefill 1 ms + 0.02 ms per token, decode 0.5 ms +
2.5 ms per sequence in the batch. A correct calibration recovers those numbers, and its cache check
is exact because the model is the engine.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import random
import threading
from http.server import ThreadingHTTPServer

import pytest

from kv_routing_sim.calib.calibrate import (
    COEFFICIENTS,
    CalibrationError,
    Engine,
    EngineInfo,
    calibrate,
    fit,
    fit_replicates,
    measure_prefill,
    ols,
    probe,
)
from kv_routing_sim.sim.cost_model import load_profile, replicate_profiles

REPO = pathlib.Path(__file__).resolve().parents[1]
QUIET = {"log": lambda *_: None}
SMALL = {"prefill_lengths": (64, 256, 1024, 2048), "reps": 2, "prefill_cached": (256, 1024),
         "prefill_new": (64, 512), "decode_batches": (1, 2, 4, 8), "decode_contexts": (32, 1024),
         "decode_tokens": 32, "check_sessions": 8, "check_turns": 3}
# The context terms given to a second mock. C2's T4 fit is 3.5e-6 and 7.6e-7; these are close.
CTX = {"MOCK_DECODE_PER_CTX_TOKEN_S": "4e-6", "MOCK_PREFILL_ATTN_S": "2e-8"}


def _serve(env: dict[str, str]):
    """A mock engine on a free port. `env` sets the mock's context terms while it is built."""
    spec = importlib.util.spec_from_file_location("phase3_dryrun",
                                                  REPO / "scripts" / "phase3_dryrun.py")
    dryrun = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dryrun)
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        engine = dryrun.MockEngine(num_blocks=4000, block_size=16, max_num_seqs=64)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    server = _Server(("127.0.0.1", 0), dryrun._handler(engine, False, 4000))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class _Server(ThreadingHTTPServer):
    """The mock's HTTP server. The queue for new connections is 5 by default: of 8 or 16 requests
    that connect at once some are dropped and come back a second later, after the others have
    finished, and the cell is then not 8 at once."""

    request_queue_size = 128
    daemon_threads = True


@pytest.fixture(scope="module")
def mock_url():
    server = _serve({})
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def ctx_mock_url():
    server = _serve(CTX)
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_calibration_recovers_the_mock_engines_own_timings(mock_url, tmp_path):
    profile, ok = calibrate(Engine(mock_url, poll_s=0.05), model="mock", gpu="mock GPU",
                            **SMALL, **QUIET)
    assert ok and profile["calibrated"] is True
    assert profile["calibration_error"] == 0.0  # the model is the engine: exact, as in Phase 3
    check = profile["_source"]["check"]
    assert check["cached_tokens_equal"] == check["cached_tokens_compared"] == check["requests"]
    assert profile["kv_cache_blocks"] == 4000  # read from the engine, never estimated
    # The mock's true coefficients, within what HTTP and JSON overhead can add on a busy machine.
    assert profile["decode_per_seq_s"] == pytest.approx(2.5e-3, rel=0.3)
    assert profile["prefill_per_token_s"] == pytest.approx(2e-5, rel=0.5)
    # This mock has no context terms: the fit must not invent a large one.
    assert profile["decode_per_ctx_token_s"] < 0.1 * float(CTX["MOCK_DECODE_PER_CTX_TOKEN_S"])
    out = tmp_path / "mock.json"
    out.write_text(json.dumps(profile))
    loaded = load_profile(out)  # the file is a profile the simulator accepts as it is
    assert loaded.calibrated and loaded.kv_cache_blocks == 4000
    # Every timing cell is measured `reps` times, and the profile keeps the fit of each repeat,
    # which `kvsim replay` uses to show how firm a replica count is.
    src = profile["_source"]
    cells = {(c["batch"], c["context"]) for c in src["decode_cells"]}
    assert len(src["decode_cells"]) == SMALL["reps"] * len(cells)
    assert sorted({c["rep"] for c in src["decode_cells"]}) == list(range(SMALL["reps"]))
    assert [r["rep"] for r in src["replicates"]] == list(range(SMALL["reps"]))
    for rep in src["replicates"]:
        assert set(COEFFICIENTS) <= set(rep)
        # The mock is the same engine on every repeat: each one finds its per-sequence cost.
        assert rep["decode_per_seq_s"] == pytest.approx(2.5e-3, rel=0.3)
    reps = replicate_profiles(out)
    assert len(reps) == SMALL["reps"] and all(r.kv_cache_blocks == 4000 for r in reps)


def test_calibration_recovers_known_context_terms(ctx_mock_url):
    """Known context terms given to the mock are recovered and kept in the profile, without which
    replica counts would be too optimistic."""
    profile, ok = calibrate(Engine(ctx_mock_url, poll_s=0.05), model="mock", **SMALL, **QUIET)
    assert ok and profile["calibration_error"] == 0.0
    assert profile["decode_per_ctx_token_s"] == pytest.approx(
        float(CTX["MOCK_DECODE_PER_CTX_TOKEN_S"]), rel=0.35)
    assert profile["prefill_attn_s"] == pytest.approx(float(CTX["MOCK_PREFILL_ATTN_S"]), rel=0.5)
    assert profile["decode_per_seq_s"] == pytest.approx(2.5e-3, rel=0.3)


def test_prefill_is_also_timed_after_a_cached_prefix(ctx_mock_url):
    """Cells with a cached prefix (the agentic case; see scripts/c3_precheck.py) are fitted with the
    cached tokens the engine reported, not the ones the design asked for."""
    profile, _ = calibrate(Engine(ctx_mock_url, poll_s=0.05), model="mock", **SMALL, **QUIET)
    points = profile["_source"]["prefill_points"]
    after = [(p["prompt_tokens"] - p["uncached_tokens"], p["uncached_tokens"]) for p in points
             if p["uncached_tokens"] < p["prompt_tokens"]]
    cells = {(c, n) for c in SMALL["prefill_cached"] for n in SMALL["prefill_new"]}
    assert set(after) == cells and len(after) == SMALL["reps"] * len(cells)
    cold = [p for p in points if p["uncached_tokens"] == p["prompt_tokens"]]
    assert len(cold) == SMALL["reps"] * len(SMALL["prefill_lengths"])
    assert profile["_source"]["notes"] == []  # this engine reports cached tokens: nothing assumed


def _synthetic(scale_by_rep: dict[int, float]) -> tuple[list[dict], list[dict]]:
    """Timing points from an engine with known coefficients, scaled per repeat, so each repeat's
    own fit must come out scaled the same way."""
    d0, d1, d2 = 0.04, 3e-4, 3.5e-6
    p0, p1, p2 = 0.0, 3e-4, 7.5e-7
    mid = (8 + 64) / 2
    prefill, decode = [], []
    for rep, x in scale_by_rep.items():
        for L in (128, 512, 1024):
            for b in (1, 2, 4, 8):
                decode.append({"rep": rep, "batch": b, "context": L, "valid": True,
                               "step_s": x * (d0 + d1 * b + d2 * b * (L + mid))})
        for c, n in ((0, 64), (0, 512), (0, 1024), (256, 64), (768, 256), (1280, 704)):
            ttft = x * (p0 + p1 * n + p2 * n * (c + n / 2) + d0 + d1 + d2 * (c + n))
            prefill.append({"rep": rep, "prompt_tokens": c + n, "uncached_tokens": n,
                            "ttft_s": ttft})
    return prefill, decode


def test_the_fit_of_each_repeat_alone_shows_how_much_the_engine_moved():
    """With the engine 10% slower in the second repeat and 5% faster in the third, the per-repeat
    fits show the drift that the pooled fit averages away."""
    prefill, decode = _synthetic({0: 1.0, 1: 1.1, 2: 0.95})
    pooled = fit(prefill, decode, output_tokens=64)
    reps = fit_replicates(prefill, decode, output_tokens=64)
    assert [r["rep"] for r in reps] == [0, 1, 2]
    for r, x in zip(reps, (1.0, 1.1, 0.95), strict=True):
        assert r["decode_per_ctx_token_s"] == pytest.approx(3.5e-6 * x)
        assert r["decode_base_s"] == pytest.approx(0.04 * x)
        assert r["prefill_per_token_s"] == pytest.approx(3e-4 * x)
        assert r["prefill_attn_s"] == pytest.approx(7.5e-7 * x)
        assert (r["decode_cells"], r["prefill_points"]) == (12, 6)
    lo, hi = (f(r["decode_per_ctx_token_s"] for r in reps) for f in (min, max))
    assert lo < pooled["decode_per_ctx_token_s"] < hi


def test_one_repeat_has_nothing_to_compare_and_a_broken_one_is_left_out():
    prefill, decode = _synthetic({0: 1.0})
    assert fit_replicates(prefill, decode, output_tokens=64) == []  # one repeat: no spread
    # Points without a "rep" key (older profiles) count as one repeat, not an error.
    untagged = ([{k: v for k, v in p.items() if k != "rep"} for p in prefill],
                [{k: v for k, v in c.items() if k != "rep"} for c in decode])
    assert fit_replicates(*untagged, output_tokens=64) == []
    # A repeat whose decode cells all preempted has no fit of its own: it is dropped, not guessed.
    prefill, decode = _synthetic({0: 1.0, 1: 1.1, 2: 0.95})
    for c in decode:
        if c["rep"] == 1:
            c["valid"] = False
    assert [r["rep"] for r in fit_replicates(prefill, decode, output_tokens=64)] == [0, 2]
    # If that leaves a single repeat, there is again nothing to compare.
    for c in decode:
        if c["rep"] == 2:
            c["valid"] = False
    assert fit_replicates(prefill, decode, output_tokens=64) == []


class _Silent(Engine):
    """Answers every completion at once and reports no per-request cached tokens. No network."""

    def __init__(self):
        super().__init__("http://silent", poll_s=0.0)
        self.sent = []

    def stream(self, model, ids, max_tokens):
        self.sent.append(len(ids))
        return {"t_send": 0.0, "t_first": 0.1, "t_last": 0.1, "t_chunks": [0.1], "error": None,
                "usage": {"prompt_tokens": len(ids), "completion_tokens": max_tokens}}


def test_cached_prefix_cells_that_do_not_fit_the_engine_are_skipped():
    engine, notes = _Silent(), []
    info = EngineInfo("http://silent", "m", "0", kv_cache_blocks=4000, block_size=16,
                      max_num_seqs=8, max_model_len=1024)
    points = measure_prefill(engine, info, random.Random(0), lengths=(64, 4096), reps=1,
                             token_range=(1000, 2000), cached=(250, 768, 1280), new=(64, 704),
                             notes=notes)
    # 4096 is cut to what the engine accepts; 250 becomes 240, whole blocks; 768 + 704 and both
    # 1280 cells exceed 1,024 tokens and are not sent.
    assert [(p["prompt_tokens"], p["uncached_tokens"]) for p in points] == [
        (64, 64), (1016, 1016), (304, 64), (944, 704), (832, 64)]
    assert max(engine.sent) <= 1016
    # No cached-token report from this engine: the designed prefix is assumed, and said so once.
    assert len(notes) == 1 and "assumed" in notes[0]


def test_the_command_lines_default_cells_are_the_librarys():
    """The parser's default cells equal the library's constants, so the documented procedure is
    the one that runs."""
    from kv_routing_sim.calib import calibrate as lib
    from kv_routing_sim.cli import _ints, build_parser

    ns = build_parser().parse_args(["calibrate", "--out", "x.json"])
    assert _ints(ns.prefill_lengths, "") == lib.DEFAULT_PREFILL_LENGTHS
    assert _ints(ns.prefill_cached, "") == lib.DEFAULT_PREFILL_CACHED
    assert _ints(ns.prefill_new, "") == lib.DEFAULT_PREFILL_NEW
    assert _ints(ns.decode_batches, "") == lib.DEFAULT_DECODE_BATCHES
    assert _ints(ns.decode_contexts, "") == lib.DEFAULT_DECODE_CONTEXTS


def test_a_wrong_block_size_is_caught_by_the_check(mock_url):
    """With 32-token blocks the model mispredicts almost every request's cached tokens, while the
    total hit rate moves by only a few percent, which is why every request is compared."""
    profile, ok = calibrate(Engine(mock_url, poll_s=0.05), model="mock", block_size=32,
                            **SMALL, **QUIET)
    assert not ok and profile["calibrated"] is False
    check = profile["_source"]["check"]
    assert check["cached_tokens_equal"] < check["cached_tokens_compared"]
    assert check["requests_that_differ"]


class _Canned(Engine):
    """An engine that answers from a dict of (method, path) -> (status, body). No network."""

    def __init__(self, answers):
        super().__init__("http://canned", poll_s=0.0)
        self.answers = answers

    def request(self, method, path, body=None, timeout=30.0):
        return self.answers.get((method, path.split("?")[0]), (404, '{"detail":"Not Found"}'))


def _answers(metrics: str) -> dict:
    return {
        ("GET", "/health"): (200, ""),
        ("GET", "/metrics"): (200, metrics),
        ("GET", "/v1/models"): (200, json.dumps({"data": [{"id": "Qwen/Qwen3-4B",
                                                           "max_model_len": 4096}]})),
        ("GET", "/version"): (200, json.dumps({"version": "0.30.0"})),
    }


PREFIX = ('vllm:prefix_cache_queries_total{engine="0"} 0.0\n'
          'vllm:prefix_cache_hits_total{engine="0"} 0.0\n')


def test_probe_reads_the_capacity_the_engine_reports():
    info_line = ('vllm:cache_config_info{block_size="16",cache_dtype="auto",'
                 'num_gpu_blocks="1537",enable_prefix_caching="True"} 1.0\n')
    info = probe(_Canned(_answers(PREFIX + info_line)))
    assert (info.model, info.version, info.kv_cache_blocks, info.block_size,
            info.max_model_len) == ("Qwen/Qwen3-4B", "0.30.0", 1537, 16, 4096)
    assert any("from vllm:cache_config_info" in n for n in info.notes)


def test_probe_never_guesses_the_capacity():
    with pytest.raises(CalibrationError, match="--kv-blocks"):
        probe(_Canned(_answers(PREFIX)))
    assert probe(_Canned(_answers(PREFIX)), kv_blocks=900).kv_cache_blocks == 900


def test_probe_refuses_an_engine_without_prefix_caching():
    with pytest.raises(CalibrationError, match="enable-prefix-caching"):
        probe(_Canned(_answers('vllm:num_requests_running{engine="0"} 0.0\n')))


def test_a_line_needs_two_distinct_points():
    assert ols([1.0, 2.0, 4.0], [3.0, 5.0, 9.0])["slope"] == pytest.approx(2.0)
    with pytest.raises(CalibrationError, match="two distinct points"):
        ols([4.0, 4.0], [1.0, 2.0])


PHASE3 = REPO / "artifacts" / "results" / "phase3_kaggle_t4"


def _real(metrics: str) -> dict:
    return {**_answers(metrics),
            ("GET", "/server_info"): (200, (PHASE3 / "server_info.json").read_text())}


def test_probe_reads_what_a_real_vllm_0_30_served():
    """Parses what vLLM 0.30.0 served on the T4 in Phase 3, not the mock's output."""
    metrics = (PHASE3 / "metrics_W2_short_r1_before.txt").read_text()
    info = probe(_Canned(_real(metrics)))
    assert (info.kv_cache_blocks, info.block_size, info.max_num_seqs) == (512, 16, 256)
    assert any("from vllm:cache_config_info" in n for n in info.notes)
    # Without that gauge, the same number comes from /server_info.
    stripped = "\n".join(ln for ln in metrics.splitlines() if "cache_config_info" not in ln)
    info = probe(_Canned(_real(stripped)))
    assert info.kv_cache_blocks == 512
    assert any("from GET /server_info" in n for n in info.notes)


def test_a_check_with_no_hit_on_the_engine_is_reported_not_crashed(mock_url, tmp_path,
                                                                    monkeypatch, capsys):
    """One check request on a cold cache hits nothing, so the hit-rate error is not defined. The
    summary says so, and the command writes the profile, not calibrated, and exits with 3."""
    lines = []
    profile, ok = calibrate(Engine(mock_url, poll_s=0.05), model="mock",
                            **{**SMALL, "check_sessions": 1, "check_turns": 1}, log=lines.append)
    assert not ok and profile["calibration_error"] is None
    assert profile["_source"]["check"]["measured"]["hits"] == 0
    assert any("error not defined (no hit on the engine) over 1 requests" in line
               for line in lines)

    from kv_routing_sim.calib import calibrate as lib
    from kv_routing_sim.cli import EXIT_NOT_CALIBRATED, main

    monkeypatch.setattr(lib, "calibrate", lambda *a, **k: (profile, False))
    out = tmp_path / "mine.json"
    assert main(["calibrate", "--engine", mock_url, "--out", str(out)]) == EXIT_NOT_CALIBRATED == 3
    assert "the engine reported no prefix-cache hit during the check" in capsys.readouterr().err
    assert json.loads(out.read_text())["calibrated"] is False


# A third review, after release 0.2.0, with a stand-in engine that keeps its cache between runs.


@pytest.fixture(scope="module")
def keeps_cache_url():
    """A mock engine with a large cache and no way to reset it, as a production vLLM is."""
    spec = importlib.util.spec_from_file_location("phase3_dryrun",
                                                  REPO / "scripts" / "phase3_dryrun.py")
    dryrun = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dryrun)
    engine = dryrun.MockEngine(num_blocks=16_000, block_size=16, max_num_seqs=64)
    server = ThreadingHTTPServer(("127.0.0.1", 0), dryrun._handler(engine, True, 16_000))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_a_second_run_never_times_prompts_the_engine_already_holds(keeps_cache_url):
    """Every run used seed 0, so a second run sent the first run's prompts again. An engine that
    still held them answered at once, and the prefill cost per token was fitted to 0. A run now
    draws its own seed, and a prompt that should be cold and is not stops the run."""
    engine = Engine(keeps_cache_url, poll_s=0.05)
    first, ok = calibrate(engine, model="mock", seed=7, **SMALL, **QUIET)
    assert ok and first["_source"]["seed"] == 7
    with pytest.raises(CalibrationError) as caught:
        calibrate(engine, model="mock", seed=7, **SMALL, **QUIET)
    assert "cached tokens for 64 cold tokens, which are random and were never sent in this " \
        "run" in str(caught.value)
    assert "run again without --seed" in str(caught.value)
    # No seed given: a new one is drawn, recorded, and the run is exact again on the same engine.
    lines = []
    again, ok = calibrate(engine, model="mock", **SMALL, log=lines.append)
    assert ok and again["calibration_error"] == 0.0
    assert again["_source"]["seed"] != 7
    assert any(line == f"seed     {again['_source']['seed']} (drawn for this run)"
               for line in lines)
    assert again["prefill_per_token_s"] == pytest.approx(2e-5, rel=0.5)


class _Warm(_Silent):
    """Reports no cached tokens per request, but its hit counter moves on every prompt."""

    def metrics(self):
        hits = float(sum(self.sent))
        return (f'vllm:prefix_cache_queries_total{{engine="0"}} {hits}\n'
                f'vllm:prefix_cache_hits_total{{engine="0"}} {hits}\n')


def test_the_engines_hit_counter_also_shows_a_prompt_that_is_not_cold():
    info = EngineInfo("http://silent", "m", "0", kv_cache_blocks=4000, block_size=16,
                      max_num_seqs=8, max_model_len=1024)
    args = {"lengths": (64, 128), "reps": 1, "token_range": (1000, 2000)}
    with pytest.raises(CalibrationError, match="found 192 cached tokens for the cold prompts"):
        measure_prefill(_Warm(), info, random.Random(0), cold_check=True, **args)
    assert len(measure_prefill(_Silent(), info, random.Random(0), **args)) == 2


def test_a_cache_too_small_for_the_check_is_refused_before_any_timing(monkeypatch):
    """It was refused after every timing run, minutes in."""
    from kv_routing_sim.calib import calibrate as lib

    info_line = ('vllm:cache_config_info{block_size="16",num_gpu_blocks="300"} 1.0\n')
    engine = _Canned(_answers(PREFIX + info_line))

    def timed(*args, **kwargs):
        raise AssertionError("a timing request was sent")

    monkeypatch.setattr(lib, "measure_prefill", timed)
    with pytest.raises(CalibrationError, match="the check needs ~.* blocks, more than half"):
        calibrate(engine, **QUIET)


def test_decode_cells_need_ten_tokens():
    """With fewer, the timing indexed past the tokens it had: an IndexError or a division by 0."""
    info_line = ('vllm:cache_config_info{block_size="16",num_gpu_blocks="4000"} 1.0\n')
    with pytest.raises(CalibrationError, match="decode_tokens must be at least 10"):
        calibrate(_Canned(_answers(PREFIX + info_line)), decode_tokens=9, **QUIET)


def test_an_address_may_end_in_the_v1_of_the_api(mock_url):
    """An OpenAI client's base URL ends in /v1, and /health is not served there."""
    assert Engine(mock_url + "/v1").base == Engine(mock_url + "/v1/").base == mock_url
    assert probe(Engine(mock_url + "/v1"), model="mock").kv_cache_blocks == 4000


def test_a_stream_that_ends_early_is_an_error_message(tmp_path):
    """The engine closes the connection mid-answer: http.client.IncompleteRead, not a traceback."""
    from http.server import BaseHTTPRequestHandler

    class Cut(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            data = b'data: {"choices": [{"text": "a"}]}\n\n'
            self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
            self.wfile.write(b"FF\r\ncut")  # a chunk of 255 bytes is announced, 3 arrive

    server = ThreadingHTTPServer(("127.0.0.1", 0), Cut)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        rec = Engine(f"http://127.0.0.1:{server.server_address[1]}").stream("m", [1, 2, 3], 4)
    finally:
        server.shutdown()
        server.server_close()
    assert rec["error"] and "IncompleteRead" in rec["error"]


def test_a_value_the_engine_does_not_report_is_unknown_not_its_default(monkeypatch, capsys):
    """`kvsim profiles --engine` printed "max_num_seqs 256 same" for an engine that never said."""
    from kv_routing_sim.calib import calibrate as lib
    from kv_routing_sim.cli import main

    info_line = ('vllm:cache_config_info{block_size="16",num_gpu_blocks="1537"} 1.0\n')
    read = probe(_Canned(_answers(PREFIX + info_line)))
    assert read.assumed == ["max_num_seqs"] and read.max_num_seqs == 256
    monkeypatch.setattr(lib, "probe", lambda *a, **k: read)
    assert main(["profiles", "--engine", "http://localhost:1", "--gpu", "Tesla T4"]) == 0
    out, err = capsys.readouterr()
    assert "max_num_seqs    not given; measured on 256" in out
    assert "block size      16  same" in out
    assert "note: the engine does not report max_num_seqs. Give it with --max-num-seqs." in err
    assert main(["profiles", "--engine", "http://localhost:1", "--gpu", "Tesla T4",
                 "--max-num-seqs", "256"]) == 0
    out, err = capsys.readouterr()
    assert "max_num_seqs    256  same" in out and "note:" not in err


def test_a_run_that_failed_its_check_does_not_replace_a_profile_that_passed(mock_url, tmp_path,
                                                                            monkeypatch, capsys):
    from kv_routing_sim.calib import calibrate as lib
    from kv_routing_sim.cli import EXIT_NOT_CALIBRATED, main

    good, ok = calibrate(Engine(mock_url, poll_s=0.05), model="mock", **SMALL, **QUIET)
    assert ok
    out = tmp_path / "mine.json"
    out.write_text(json.dumps(good))
    bad = {**good, "calibrated": False, "calibration_error": 0.2}
    monkeypatch.setattr(lib, "calibrate", lambda *a, **k: (bad, False))
    assert main(["calibrate", "--engine", mock_url, "--out", str(out)]) == EXIT_NOT_CALIBRATED
    err = capsys.readouterr().err
    assert json.loads(out.read_text())["calibrated"] is True
    other = tmp_path / "mine.not-calibrated.json"
    assert json.loads(other.read_text())["calibrated"] is False
    assert f"{out} holds a calibrated profile and was left as it is" in err
    assert f"wrote {other} — not calibrated" in err
    # With nothing calibrated in its place, the profile is written where it was asked for.
    out.unlink()
    assert main(["calibrate", "--engine", mock_url, "--out", str(out)]) == EXIT_NOT_CALIBRATED
    assert json.loads(out.read_text())["calibrated"] is False


def test_the_command_checks_its_options_and_takes_no_cached_prefix(mock_url, tmp_path, capsys):
    from kv_routing_sim.cli import main

    out = tmp_path / "mine.json"
    with pytest.raises(SystemExit, match="--decode-tokens must be at least 10"):
        main(["calibrate", "--engine", mock_url, "--out", str(out), "--decode-tokens", "9"])
    with pytest.raises(SystemExit, match="--seed must be at least 0"):
        main(["calibrate", "--engine", mock_url, "--out", str(out), "--seed", "-1"])
    with pytest.raises(SystemExit, match="--prefill-new must be whole numbers of at least 1"):
        main(["calibrate", "--engine", mock_url, "--out", str(out), "--prefill-new", "0"])
    # The help says that 0 means no cached prefix, and the command refused it.
    assert main(["calibrate", "--engine", mock_url + "/v1", "--out", str(out), "--model", "mock",
                 "--prefill-cached", "0", "--prefill-lengths", "64,256,1024,2048", "--reps", "2",
                 "--decode-batches", "1,2,4,8", "--decode-contexts", "32,1024",
                 "--decode-tokens", "32", "--check-sessions", "8"]) == 0
    capsys.readouterr()
    profile = json.loads(out.read_text())
    assert profile["calibrated"] is True
    points = profile["_source"]["prefill_points"]
    assert points and all(p["uncached_tokens"] == p["prompt_tokens"] for p in points)


def test_a_first_token_time_that_does_not_grow_with_the_prompt_is_refused(monkeypatch):
    """A prefill cost of zero per token would make every prompt as cheap as a cached one. It was
    written into the profile, with the words "its timings are measured"."""
    from kv_routing_sim.calib import calibrate as lib

    prefill, decode = _synthetic({0: 1.0, 1: 1.0})
    flat = [{**p, "ttft_s": 0.05} for p in prefill]
    monkeypatch.setattr(lib, "measure_prefill", lambda *a, **k: flat)
    monkeypatch.setattr(lib, "measure_decode", lambda *a, **k: decode)
    info_line = ('vllm:cache_config_info{block_size="16",num_gpu_blocks="4000"} 1.0\n')
    with pytest.raises(CalibrationError, match="did not grow with the number of new prompt "
                                               "tokens.*a wider --prefill-lengths"):
        calibrate(_Canned(_answers(PREFIX + info_line)), **QUIET)


# The check of release 0.2.1, first round: a reviewer with a stand-in engine that misbehaves.

CAPACITY = 'vllm:cache_config_info{block_size="16",num_gpu_blocks="4000"} 1.0\n'


class _Scripted(_Canned):
    """A canned engine whose completions follow a rule, and whose counters follow what was sent.

    `gap_s` is the time between two tokens, `buffered` passes every token on at one instant,
    `foreign` adds prompt tokens that this command never sent to the engine's query counter,
    with every completion.
    """

    def __init__(self, *, gap_s=0.004, buffered=False, foreign=0, details=True):
        super().__init__(_answers(PREFIX + CAPACITY))
        self.gap_s, self.buffered, self.foreign, self.details = gap_s, buffered, foreign, details
        self.clock, self.queries, self.hits, self.seen = 0.0, 0, 0, set()
        self.cell_start, self.lock = None, threading.Lock()

    def request(self, method, path, body=None, timeout=30.0):
        if path.split("?")[0] == "/metrics":
            self.cell_start = None  # the counters are read between two cells
            return 200, (f'vllm:prefix_cache_queries_total{{engine="0"}} '
                         f'{float(self.queries)}\n'
                         f'vllm:prefix_cache_hits_total{{engine="0"}} {float(self.hits)}\n'
                         + CAPACITY)
        return super().request(method, path, body, timeout)

    def stream(self, model, ids, max_tokens):
        from kv_routing_sim.traces.hashing import chain_hashes

        with self.lock:
            self.prompt_tokens_sent += len(ids)
            blocks = chain_hashes(ids, 16)
            cached = 0
            for block in blocks[:(len(ids) - 1) // 16]:
                if block not in self.seen:
                    break
                cached += 16
            self.seen.update(blocks)
            self.queries += len(ids) + self.foreign
            self.hits += cached
            # The requests of one decode cell come from threads of their own and run together:
            # they start at one time. A request from the main thread runs alone.
            if threading.current_thread() is threading.main_thread():
                start = self.clock
            else:
                if self.cell_start is None:
                    self.cell_start = self.clock
                start = self.cell_start
            first = start + 0.002 + 2e-5 * (len(ids) - cached)
            chunks = [first if self.buffered else first + k * self.gap_s
                      for k in range(max_tokens)]
            self.clock = max(self.clock, chunks[-1] + 1.0)
        usage = {"prompt_tokens": len(ids), "completion_tokens": max_tokens}
        if self.details:
            usage["prompt_tokens_details"] = {"cached_tokens": cached}
        return {"t_send": start, "t_first": first, "t_last": chunks[-1], "t_chunks": chunks,
                "usage": usage, "error": None}


def test_a_scripted_engine_that_behaves_is_calibrated():
    """The base case of the tests below: nothing wrong, so nothing is refused."""
    profile, ok = calibrate(_Scripted(), **SMALL, **QUIET)
    assert ok and profile["calibration_error"] == 0.0
    assert profile["prefill_per_token_s"] == pytest.approx(2e-5, rel=0.3)
    assert all(c["token_time_share"] > 0.5 for c in profile["_source"]["decode_cells"])


def test_a_stream_passed_on_in_one_piece_is_refused():
    """A proxy that buffers hands over all tokens at once. The decode step was fitted as a few
    microseconds, and the profile was written as calibrated."""
    with pytest.raises(CalibrationError, match="did not arrive one by one: less than a "
                                               "hundredth of a request's time.*a proxy that "
                                               "buffers"):
        calibrate(_Scripted(buffered=True), **SMALL, **QUIET)


def test_other_traffic_during_the_check_is_refused():
    """The engine counted more prompt tokens than the command sent: someone else was there."""
    with pytest.raises(CalibrationError) as caught:
        calibrate(_Scripted(foreign=160), **SMALL, **QUIET)
    assert "Something else is sending requests to it" in str(caught.value)


def test_without_cached_tokens_for_each_request_the_total_must_be_exact():
    """A block size of 8 on an engine with 16 moved the total hit rate by 2.6%, inside the
    limit, and an engine that reports no cached tokens per request has nothing else to show."""
    exact, ok = calibrate(_Scripted(details=False), **SMALL, **QUIET)
    assert ok and exact["_source"]["check"]["total_exact"] is True

    class _OffByABlock(_Scripted):
        """Counts one block less than it reuses, in a third of its requests."""

        def stream(self, model, ids, max_tokens):
            before = self.hits
            rec = super().stream(model, ids, max_tokens)
            if self.hits - before >= 32 and len(ids) % 3 == 0:
                self.hits -= 16
            return rec

    off, ok = calibrate(_OffByABlock(details=False), **SMALL, **QUIET)
    check = off["_source"]["check"]
    assert not ok and off["calibrated"] is False
    assert 0 < check["relative_error"] < 0.05 and check["total_exact"] is False


@pytest.mark.parametrize(("plan", "message"), [
    ({"decode_batches": (4,)}, r"the plan leaves 2 \(batch sizes \[4\], contexts \[32, 1024\]\)"),
    ({"decode_batches": (1, 2), "decode_contexts": (512,)}, "two batch sizes and two contexts"),
    ({"prefill_lengths": (64,)}, "prompts of different lengths, and this plan has one"),
    ({"prefill_lengths": (5000, 9000)}, "this plan has one"),  # both cut to the model's limit
    ({"decode_tokens": 5000}, "leaves no room for a prompt"),
    ({"check_sessions": 2, "check_turns": 70}, "the check's longest prompt has"),
    ({"token_range": (1000, 1001)}, "must span at least 1,000 ids"),
])
def test_a_plan_that_cannot_give_a_fit_is_refused_before_any_timing(plan, message):
    """Each of these ran every timing request first, and failed or wrote a zero afterwards."""

    class _NoTiming(_Scripted):
        def stream(self, model, ids, max_tokens):
            raise AssertionError("a request was timed")

    with pytest.raises(CalibrationError, match=message):
        calibrate(_NoTiming(), **{**SMALL, **plan}, **QUIET)


def test_a_failed_decode_request_stops_the_run_with_its_reason():
    """Failures in the decode stage were passed over: each cell of a dead engine waited a full
    timeout, and the run ended hours later with "fewer than three usable decode cells"."""

    class _DiesInDecode(_Scripted):
        def stream(self, model, ids, max_tokens):
            rec = super().stream(model, ids, max_tokens)
            if max_tokens > 1:
                rec["error"] = "HTTP 500: out of memory"
            return rec

    with pytest.raises(CalibrationError, match=r"decode request \(1 at once, 32 prompt tokens\) "
                                               "failed: HTTP 500: out of memory"):
        calibrate(_DiesInDecode(), **SMALL, **QUIET)

    class _TwoTokensAPiece(_Scripted):
        def stream(self, model, ids, max_tokens):
            rec = super().stream(model, ids, max_tokens)
            if max_tokens > 1:
                rec["t_chunks"] = rec["t_chunks"][::2]
            return rec

    with pytest.raises(CalibrationError, match="32 tokens came in 16 pieces of the stream"):
        calibrate(_TwoTokensAPiece(), **SMALL, **QUIET)


def test_the_same_seed_is_stopped_at_the_check_too():
    """A small cache had dropped the timing prompts of the first run but still held the check's.
    The second run then "missed the hit rate by 25%" and blamed the block size."""
    engine = _Scripted()
    calibrate(engine, seed=3, **SMALL, **QUIET)
    kept = {h for h in engine.seen}
    engine.seen = set()  # the timing prompts are gone from the cache
    from kv_routing_sim.calib.calibrate import check_workload
    from kv_routing_sim.traces.hashing import chain_hashes

    for _, ids in check_workload(random.Random("check-3"), SMALL["check_sessions"],
                                 SMALL["check_turns"], (1000, 30000)):
        engine.seen.update(chain_hashes(ids, 16))  # the check's prompts are still there
    assert engine.seen <= kept
    with pytest.raises(CalibrationError, match="cached tokens for the first prompt of the check"):
        calibrate(engine, seed=3, **SMALL, **QUIET)


@pytest.mark.parametrize(("change", "message"), [
    ({("GET", "/v1/models"): (200, "[1, 2]")}, "listed no model; pass --model"),
    ({("GET", "/v1/models"): (200, '{"data": ["a", "b"]}')}, "listed no model; pass --model"),
    ({("GET", "/v1/models"): (200, '{"data": [{"object": "model"}]}')}, "listed no model"),
    ({("GET", "/v1/models"): (401, "")}, "wants an API key. Give it with --api-key"),
    ({("GET", "/metrics"): (200, PREFIX + CAPACITY.replace("1.0", "one"))}, None),
    ({("GET", "/metrics"): (200, PREFIX.replace("0.0", "many") + CAPACITY)},
     "holds a value for vllm:prefix_cache_queries that is not a number"),
    ({("GET", "/metrics"): (200, PREFIX + CAPACITY.replace(
        'block_size="16"', 'block_size="16",enable_prefix_caching="False"'))},
     "enable_prefix_caching=False"),
])
def test_an_answer_of_an_unexpected_shape_is_one_line_never_a_traceback(change, message):
    engine = _Canned({**_answers(PREFIX + CAPACITY), **change})
    if message is None:
        assert probe(engine).kv_cache_blocks == 4000
        return
    with pytest.raises(CalibrationError, match=message):
        probe(engine)


def test_odd_answers_that_carry_no_value_are_read_as_no_value():
    answers = {**_answers(PREFIX + CAPACITY),
               ("GET", "/version"): (200, '"0.30.0"'),
               ("GET", "/server_info"): (200, '[{"cache_config": 5}]')}
    info = probe(_Canned(answers))
    assert info.version == "unknown" and info.max_num_seqs == 256
    answers[("GET", "/server_info")] = (200, '{"cache_config": "x", "scheduler_config": [1]}')
    assert probe(_Canned(answers)).block_size == 16


def test_an_option_that_contradicts_the_engine_is_refused():
    """`--block-size 8` replaced the 16 that the engine itself reports, and the profile was
    written for an engine that does not exist."""
    engine = _Canned(_answers(PREFIX + CAPACITY))
    with pytest.raises(CalibrationError, match="reports blocks of 16, and --block-size says 8"):
        probe(engine, block_size=8)
    with pytest.raises(CalibrationError, match="a KV cache of 4,000, and --kv-blocks says"):
        probe(engine, kv_blocks=100_000)
    assert probe(engine, block_size=16, kv_blocks=4000).kv_cache_blocks == 4000
    # An engine that does not report a value takes it from the option, as before.
    silent = _Canned(_answers(PREFIX))
    assert probe(silent, kv_blocks=777, block_size=32).block_size == 32
    # `kvsim profiles --engine` does not use the capacity, and must not ask for it.
    assert probe(silent, need_capacity=False).kv_cache_blocks == 0
    with pytest.raises(CalibrationError, match="could not read the engine's KV capacity"):
        probe(silent)


def test_lines_of_a_stream_that_are_not_tokens_do_not_break_it():
    """A keep-alive, a usage that is a number, and an error sent inside the stream."""
    from http.server import BaseHTTPRequestHandler

    seen = {}

    class Odd(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            seen["key"] = self.headers.get("Authorization")
            body = (b'data: "ping"\n\ndata: {"usage": 5}\n\n'
                    b'data: {"choices": [{"text": "a"}]}\n\n'
                    b'data: {"error": {"message": "out of memory"}}\n\n')
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Odd)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        engine = Engine(f"http://127.0.0.1:{server.server_address[1]}", api_key="secret")
        rec = engine.stream("m", [1, 2, 3], 4)
    finally:
        server.shutdown()
        server.server_close()
    assert rec["usage"] is None and len(rec["t_chunks"]) == 1
    assert "out of memory" in rec["error"]
    assert seen["key"] == "Bearer secret" and engine.prompt_tokens_sent == 3


def test_the_command_refuses_a_plan_with_one_value_before_it_asks_the_engine(tmp_path):
    from kv_routing_sim.cli import main

    out = str(tmp_path / "p.json")
    for flag in ("--decode-batches", "--decode-contexts", "--prefill-lengths"):
        with pytest.raises(SystemExit, match=f"{flag} needs at least two different values"):
            main(["calibrate", "--engine", "http://127.0.0.1:1", "--out", out, flag, "64"])
    with pytest.raises(SystemExit, match="--token-range must span at least 1,000 token ids"):
        main(["calibrate", "--engine", "http://127.0.0.1:1", "--out", out,
              "--token-range", "1000,1001"])


def test_a_stream_cut_before_its_usage_block_is_named():
    """An engine that stops in the middle of a stream sends tokens and no usage block. The reason
    given was "the engine counted None prompt tokens"."""
    from kv_routing_sim.calib.calibrate import _check

    cut = {"error": None, "t_first": 1.0, "t_last": 2.0, "t_chunks": [1.0, 2.0], "usage": None}
    assert _check(cut, 64, 8).startswith("the stream ended without its usage block")
    whole = {**cut, "usage": {"prompt_tokens": 65, "completion_tokens": 8}}
    assert _check(whole, 64, 8) == "the engine counted 65 prompt tokens, we sent 64"
    assert _check({**cut, "usage": {"prompt_tokens": 64, "completion_tokens": 8}}, 64, 8) is None


@pytest.mark.skipif(os.name == "nt", reason="the test sends SIGINT to a child process")
def test_ctrl_c_ends_a_calibration_at_once_while_requests_wait(tmp_path):
    """The decode stage sends its requests from threads. With an engine that has stopped
    answering, Ctrl-C held the command until every request timed out."""
    import signal
    import subprocess
    import sys
    import time

    child = (
        "import sys, time\n"
        "from concurrent.futures import ThreadPoolExecutor\n"
        "import kv_routing_sim.calib.calibrate as c\n"
        "from kv_routing_sim import cli\n"
        "def stalled(*args, **kwargs):\n"
        "    print('ready', flush=True)\n"
        "    with ThreadPoolExecutor(2) as pool:\n"
        "        list(pool.map(lambda _: time.sleep(60), range(2)))\n"
        "c.calibrate = stalled\n"
        "args = ['calibrate', '--engine', 'http://127.0.0.1:9', '--out', sys.argv[1]]\n"
        "sys.exit(cli.main(args))\n")
    out = tmp_path / "p.json"
    proc = subprocess.Popen([sys.executable, "-c", child, str(out)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "ready"
        time.sleep(0.5)  # the main thread is now waiting for the two requests
        sent = time.monotonic()
        proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=20)
        took = time.monotonic() - sent
    finally:
        proc.kill()
    assert proc.returncode == 130
    assert took < 10
    assert err.strip().splitlines()[-1] == "stopped. No profile was written."
    assert not out.exists()


# What a second review of the candidate found: profiles marked calibrated with wrong timings.


class _Bursts(_Scripted):
    """A proxy that passes the stream on a buffer at a time: `per_burst` tokens at one instant."""

    def __init__(self, per_burst, **kwargs):
        super().__init__(**kwargs)
        self.per_burst = per_burst

    def stream(self, model, ids, max_tokens):
        rec = super().stream(model, ids, max_tokens)
        chunks = rec["t_chunks"]
        # Every token is held until the last one of its burst has been generated.
        rec["t_chunks"] = [chunks[min(len(chunks) - 1, (k // self.per_burst + 1)
                                      * self.per_burst - 1)] for k in range(len(chunks))]
        rec["t_first"], rec["t_last"] = rec["t_chunks"][0], rec["t_chunks"][-1]
        return rec


@pytest.mark.parametrize("per_burst", [2, 4, 16])
def test_a_stream_passed_on_a_buffer_at_a_time_is_refused(per_burst):
    """The step was fitted from the last token and the ninth. With a buffer of 16 tokens that is
    one burst or none, and the profile had a decode step of a fifth of the truth, calibrated."""
    with pytest.raises(CalibrationError, match="came in the same instant as the token before"):
        calibrate(_Bursts(per_burst), **SMALL, **QUIET)


def test_tokens_closer_together_than_an_engine_makes_them_are_refused():
    """A whole answer handed over at once by a fast engine: the request is short, so more than
    a hundredth of it lies between the first token and the last, and the first rule passed."""
    with pytest.raises(CalibrationError, match="microseconds apart, which is faster than an "
                                               "engine generates them"):
        calibrate(_Scripted(gap_s=5e-5), **SMALL, **QUIET)


class _BatchOf(_Scripted):
    """An engine that runs `limit` requests at once. The others of a cell wait for these."""

    def __init__(self, limit, **kwargs):
        super().__init__(**kwargs)
        self.limit, self.in_cell = limit, 0

    def request(self, method, path, body=None, timeout=30.0):
        if path.split("?")[0] == "/metrics":
            self.in_cell = 0
        return super().request(method, path, body, timeout)

    def stream(self, model, ids, max_tokens):
        rec = super().stream(model, ids, max_tokens)
        with self.lock:
            if threading.current_thread() is not threading.main_thread():
                self.in_cell += 1
                waits = (self.in_cell - 1) // self.limit   # groups that run before this one
                shift = waits * (rec["t_last"] - rec["t_send"] + 0.001)
                rec = {**rec, "t_first": rec["t_first"] + shift, "t_last": rec["t_last"] + shift,
                       "t_chunks": [t + shift for t in rec["t_chunks"]]}
        return rec


def test_a_cell_whose_requests_did_not_run_together_is_refused():
    """vLLM does not serve its batch limit outside development mode, so the command assumed 256.
    An engine that takes 4 at once timed "8 at once" as 4, and the fit was written calibrated."""
    with pytest.raises(CalibrationError) as caught:
        calibrate(_BatchOf(4), **SMALL, **QUIET)
    message = str(caught.value)
    assert "decode cell (8 at once, 32 prompt tokens): its 8 requests never decoded all at the " \
        "same time, in two tries. 4 of them had their first token before any had its last." \
        in message
    assert "pass --max-num-seqs with the engine's own value" in message
    # With the limit given, the cells stay within it and the run is calibrated.
    _, ok = calibrate(_BatchOf(4), max_num_seqs=4, **SMALL, **QUIET)
    assert ok


class _OtherTrafficThenQuiet(_Scripted):
    """Other requests reach the engine during the timing and stop before the check."""

    def __init__(self, stop_after, **kwargs):
        super().__init__(**kwargs)
        self.stop_after, self.calls = stop_after, 0

    def stream(self, model, ids, max_tokens):
        with self.lock:
            self.calls += 1
            if self.calls <= self.stop_after:
                self.queries += 100
        return super().stream(model, ids, max_tokens)


def test_other_traffic_during_the_timing_is_refused_though_the_check_is_clean():
    with pytest.raises(CalibrationError, match="prompt tokens during the timing, and this "
                                               "command sent .* Something else is sending"):
        calibrate(_OtherTrafficThenQuiet(20), **SMALL, **QUIET)


class _HalfElsewhere(_Scripted):
    """Two engines behind one address: every second request of a cell goes to the other one,
    and this one's counters never see it."""

    def stream(self, model, ids, max_tokens):
        rec = super().stream(model, ids, max_tokens)
        with self.lock:
            if threading.current_thread() is not threading.main_thread():
                self.flip = not getattr(self, "flip", False)
                if self.flip:
                    self.queries -= len(ids)
        return rec


def test_requests_answered_by_another_engine_are_refused():
    with pytest.raises(CalibrationError, match="more than one engine answers at this address"):
        calibrate(_HalfElsewhere(), **SMALL, **QUIET)


class _OneSlowRequest(_Scripted):
    """One prefill request takes seconds longer than its tokens explain."""

    def __init__(self, which, extra_s, **kwargs):
        super().__init__(**kwargs)
        self.which, self.extra_s, self.count = which, extra_s, 0

    def stream(self, model, ids, max_tokens):
        rec = super().stream(model, ids, max_tokens)
        if max_tokens == 1:
            self.count += 1
            if self.count == self.which:
                rec = {**rec, "t_first": rec["t_first"] + self.extra_s,
                       "t_last": rec["t_last"] + self.extra_s,
                       "t_chunks": [t + self.extra_s for t in rec["t_chunks"]]}
        return rec


def test_a_prefill_fit_that_one_slow_request_spoiled_is_refused():
    """The profile said "prefill 0.000 ms per new token, R² 0.00" and was calibrated."""
    with pytest.raises(CalibrationError, match="does not follow the number of new prompt "
                                               "tokens|did not grow with the number"):
        calibrate(_OneSlowRequest(5, 0.5), **SMALL, **QUIET)


def test_a_redirect_is_refused_with_its_target_and_the_key_stays_here():
    """urllib follows a redirect, turns the POST into a GET and sends the Authorization header
    to the new address."""
    from http.server import BaseHTTPRequestHandler

    seen = []

    class Redirects(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(301)
            self.send_header("Location", "http://127.0.0.1:9/elsewhere")
            self.end_headers()

    server = _Server(("127.0.0.1", 0), Redirects)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        engine = Engine(f"http://127.0.0.1:{server.server_address[1]}", api_key="secret")
        with pytest.raises(CalibrationError, match="answers with a redirect \\(HTTP 301\\) to "
                                                   "http://127.0.0.1:9/elsewhere"):
            probe(engine)
    finally:
        server.shutdown()
        server.server_close()
    assert seen == ["Bearer secret"]  # one request, to the address that was given


def test_the_timeout_is_for_the_whole_request_not_for_its_silence():
    """A gateway that sends a keep-alive comment every moment kept a stalled stream open for
    ever: the timeout only counted the time without any byte."""
    import time
    from http.server import BaseHTTPRequestHandler

    class KeepAlives(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for _ in range(200):
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    time.sleep(0.05)
            except OSError:
                pass

    server = _Server(("127.0.0.1", 0), KeepAlives)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        engine = Engine(f"http://127.0.0.1:{server.server_address[1]}", timeout_s=0.5)
        began = time.monotonic()
        rec = engine.stream("m", [1, 2, 3], 4)
        took = time.monotonic() - began
    finally:
        server.shutdown()
        server.server_close()
    assert rec["error"].startswith("no answer within 0.5 s (--timeout)")
    assert took < 3


def test_a_key_that_the_engine_refuses_is_not_called_missing():
    answers = {**_answers(PREFIX + CAPACITY), ("GET", "/v1/models"): (401, "{}")}
    with pytest.raises(CalibrationError, match="the engine wants an API key"):
        probe(_Canned(answers))
    engine = _Canned(answers)
    engine.api_key = "wrong"
    with pytest.raises(CalibrationError, match="the engine did not take the API key"):
        probe(engine)


def test_a_proxy_from_the_environment_is_said(monkeypatch):
    from kv_routing_sim.calib.calibrate import proxy_from_environment

    for name in ("http_proxy", "HTTP_PROXY", "no_proxy", "NO_PROXY", "https_proxy",
                 "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    assert proxy_from_environment("http://engine.test:8000") is None
    monkeypatch.setenv("http_proxy", "http://user:pass@proxy.test:3128")
    assert proxy_from_environment("http://engine.test:8000") == "proxy.test:3128"
    monkeypatch.setenv("no_proxy", "engine.test")
    assert proxy_from_environment("http://engine.test:8000") is None
    monkeypatch.delenv("no_proxy")
    answers = _answers(PREFIX + CAPACITY)
    assert any("requests go through the proxy proxy.test:3128" in note
               for note in probe(_Canned(answers)).notes)


class _AllAtTheEnd(_Scripted):
    """A proxy that hands each answer over whole when it is complete, and the answers of one cell
    complete a moment apart."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.nth = 0

    def stream(self, model, ids, max_tokens):
        rec = super().stream(model, ids, max_tokens)
        with self.lock:
            self.nth += 1
            end = rec["t_last"] + 0.0005 * (self.nth % 7)
        return {**rec, "t_first": end, "t_last": end, "t_chunks": [end] * len(rec["t_chunks"])}


def test_answers_handed_over_whole_are_called_that_and_not_requests_that_waited():
    """Each answer arrives at its end, so one seems to start after another has ended. The reason
    given was a batch limit below 2."""
    with pytest.raises(CalibrationError) as caught:
        calibrate(_AllAtTheEnd(), **SMALL, **QUIET)
    assert "did not arrive one by one" in str(caught.value)
    assert "ran together" not in str(caught.value)



# What the third review found: a prefill budget per step, a remote engine, a failed first request.


class _Staggered(_Scripted):
    """An engine that reads each prompt of a decode cell in two steps of its own, one prompt
    after another, as vLLM does when its limit on prompt tokens per step is below the cell's.
    A step that prefills takes `prefill_s`, a step that only decodes `step_s`. Request k of a cell
    has its first token at the end of step 2(k + 1), and one more token at the end of each step
    after that."""

    def __init__(self, prefill_s=0.010, step_s=0.004, **kwargs):
        super().__init__(**kwargs)
        self.prefill_s, self.step_s, self.in_cell = prefill_s, step_s, 0
        self.cell_size = 1  # the test sets it before each cell

    def request(self, method, path, body=None, timeout=30.0):
        if path.split("?")[0] == "/metrics":
            self.in_cell = 0
        return super().request(method, path, body, timeout)

    def stream(self, model, ids, max_tokens):
        rec = super().stream(model, ids, max_tokens)
        if threading.current_thread() is threading.main_thread():
            return rec
        with self.lock:
            k = self.in_cell
            self.in_cell += 1
        b = self.cell_size

        def end_of(step):  # steps 1 to 2b prefill, the ones after only decode
            return (self.cell_start + min(step, 2 * b) * self.prefill_s
                    + max(0, step - 2 * b) * self.step_s)

        chunks = [end_of(2 * (k + 1) + j) for j in range(max_tokens)]
        with self.lock:
            self.clock = max(self.clock, chunks[-1] + 1.0)
        return {**rec, "t_send": self.cell_start, "t_first": chunks[0], "t_last": chunks[-1],
                "t_chunks": chunks}


def test_a_cell_whose_prompts_are_read_over_several_steps_is_timed_on_its_decode_steps(
        monkeypatch):
    """With a limit on prompt tokens per step the requests of a cell start steps apart, and a
    request was timed from its own token 8, over steps that still prefilled others. The context
    term came out at 0.4 to 1.35 times the truth, and the profile was calibrated."""
    from kv_routing_sim.calib import calibrate as lib

    engine = _Staggered()
    real = lib.measure_decode

    def per_cell(*args, **kw):
        rows = []
        for L, b in lib.decode_cells(args[1], kw["batches"], kw["contexts"],
                                     kw["output_tokens"]):
            engine.cell_size = b
            rows += real(*args, **{**kw, "batches": (b,), "contexts": (L,), "reps": 1})
        return rows

    monkeypatch.setattr(lib, "measure_decode", per_cell)
    monkeypatch.setattr(lib, "check_plan", lambda *a, **k: None)
    profile, ok = calibrate(engine, **{**SMALL, "reps": 1}, **QUIET)
    assert ok
    cells = profile["_source"]["decode_cells"]
    assert {c["batch"] for c in cells} == {1, 2, 4, 8}
    # Every cell is timed on steps that only decode, also the cell of 8, whose last request
    # starts at step 16 while its first is timed from step 10.
    assert all(c["step_s"] == pytest.approx(0.004, rel=1e-6) for c in cells)
    assert profile["decode_base_s"] == pytest.approx(0.004, rel=0.02)

    # With too few tokens for a span in which all decode, the run stops and names the causes.
    engine = _Staggered()
    with pytest.raises(CalibrationError) as caught:
        calibrate(engine, **{**SMALL, "reps": 1, "decode_tokens": 10}, **QUIET)
    message = str(caught.value)
    assert "never decoded all at the same time" in message
    assert "max_num_batched_tokens" in message and "give more --decode-tokens" in message
    assert "pass --max-num-seqs" in message


class _Remote(_Scripted):
    """An engine on another machine: every request takes `network_s` more, /health too."""

    def __init__(self, network_s=0.05, **kwargs):
        super().__init__(**kwargs)
        self.network_s = network_s

    def request(self, method, path, body=None, timeout=30.0):
        import time

        if path.split("?")[0] == "/health":
            time.sleep(self.network_s)
        return super().request(method, path, body, timeout)

    def stream(self, model, ids, max_tokens):
        rec = super().stream(model, ids, max_tokens)
        shift = self.network_s
        return {**rec, "t_first": rec["t_first"] + shift, "t_last": rec["t_last"] + shift,
                "t_chunks": [t + shift for t in rec["t_chunks"]]}


def test_the_network_round_trip_is_not_fitted_as_prefill_time():
    """With 150 ms to a remote engine the fixed cost of a prefill came out at 0.15 s, and replay
    sized twice the fleet."""
    near, ok = calibrate(_Scripted(), **SMALL, **QUIET)
    far, ok_far = calibrate(_Remote(0.05), **SMALL, **QUIET)
    assert ok and ok_far
    assert far["_source"]["network_round_trip_s"] == pytest.approx(0.05, abs=0.01)
    assert far["prefill_base_s"] == pytest.approx(near["prefill_base_s"], abs=0.005)
    assert far["prefill_per_token_s"] == pytest.approx(near["prefill_per_token_s"], rel=0.2)


class _FirstFails(_Scripted):
    """The first completion is answered with HTTP 503, as by an engine still starting."""

    def stream(self, model, ids, max_tokens):
        rec = super().stream(model, ids, max_tokens)
        if not getattr(self, "failed", False):
            self.failed = True
            return {**rec, "error": "HTTP 503: not ready"}
        return rec


def test_a_failed_first_request_stops_the_run_at_once():
    """The warm-up was not checked: the run timed everything and then blamed a second engine."""
    with pytest.raises(CalibrationError, match="the first request to the engine failed: HTTP "
                                               "503: not ready"):
        calibrate(_FirstFails(), **SMALL, **QUIET)


class _Attention(_Scripted):
    """Prefill costs 2 ms + 20 us a new token + `attn` a new token per token attended, and the
    first token comes at the end of a step that also decodes, as in vLLM and the simulator."""

    def __init__(self, attn, **kwargs):
        super().__init__(**kwargs)
        self.attn = attn

    def stream(self, model, ids, max_tokens):
        rec = super().stream(model, ids, max_tokens)
        if max_tokens != 1:
            return rec
        cached = rec["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
        n = len(ids) - cached
        extra = self.attn * n * (cached + n / 2) + self.gap_s
        return {**rec, "t_first": rec["t_first"] + extra, "t_last": rec["t_last"] + extra,
                "t_chunks": [t + extra for t in rec["t_chunks"]]}


@pytest.mark.parametrize("attn", [0.0, 6e-9, 2e-8])
def test_the_prefill_fit_recovers_a_known_attention_term(attn):
    """A reviewer saw the attention term at 1.1 to 1.6 times the truth of a stand-in engine. On
    an engine whose timing has the simulator's own form the fit is exact."""
    profile, ok = calibrate(_Attention(attn), **SMALL, **QUIET)
    assert ok
    assert profile["prefill_attn_s"] == pytest.approx(attn, abs=1e-12)
    assert profile["prefill_per_token_s"] == pytest.approx(2e-5, rel=1e-6)
    # Less the few microseconds that a request to this engine takes here (`network_round_trip`).
    assert profile["prefill_base_s"] == pytest.approx(0.002, abs=1e-5)



def test_a_short_common_span_is_not_stretched_into_steps_of_a_smaller_batch():
    """Eight requests start two steps apart, with steps of 10 ms while prompts are read and of
    4 ms after. With 24 tokens most gaps of an early request are long ones. Half of a typical
    gap as slack took in the steps after the first request had ended, when fewer requests run.
    The slack is half of the shortest gap, and every request timed gives the step of all
    eight."""
    from kv_routing_sim.calib.calibrate import DECODE_SKIP_TOKENS, _common_steps

    prefill_s, step_s, b, tokens = 0.010, 0.004, 8, 24

    def end_of(step):   # steps 1 to 2b read prompts, and a step with fewer requests is shorter
        return min(step, 2 * b) * prefill_s + max(0, step - 2 * b) * step_s

    recs = []
    for k in range(b):
        chunks = [end_of(2 * (k + 1) + j) for j in range(tokens)]
        # After the first request has ended, each step is shorter by the request that left.
        first_done = end_of(2 + tokens - 1)
        chunks = [t if t <= first_done else first_done + (t - first_done) * 0.5 for t in chunks]
        recs.append({"t_send": 0.0, "t_first": chunks[0], "t_last": chunks[-1],
                     "t_chunks": chunks})
    steps = _common_steps(recs, DECODE_SKIP_TOKENS)
    assert steps and all(s == pytest.approx(step_s, rel=1e-9) for s in steps)


def test_a_refusal_inside_a_decode_cell_keeps_its_own_words():
    """A request of a cell that is refused, such as by a redirect, raised an error that the
    guard for "cannot start a thread" took for its own."""
    class _RefusesInACell(_Scripted):
        def stream(self, model, ids, max_tokens):
            if threading.current_thread() is not threading.main_thread():
                raise CalibrationError("http://engine answers with a redirect (HTTP 301)")
            return super().stream(model, ids, max_tokens)

    with pytest.raises(CalibrationError) as caught:
        calibrate(_RefusesInACell(), **SMALL, **QUIET)
    assert str(caught.value) == "http://engine answers with a redirect (HTTP 301)"
