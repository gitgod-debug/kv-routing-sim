"""The replay service shared by the command line and the browser page."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys

import pytest

import kv_routing_sim
from kv_routing_sim import browser
from kv_routing_sim.cli import main
from kv_routing_sim.report import recommendation_notes
from kv_routing_sim.service import ConfigError, ReplayOptions, replay
from kv_routing_sim.traces.generator import AgenticWorkload

PROFILE = "t4-qwen3-4b-vllm0.30.0-ctx"
T4_PRICE_USD = 0.526


@pytest.fixture(scope="module")
def trace(tmp_path_factory):
    path = tmp_path_factory.mktemp("service") / "t.jsonl"
    AgenticWorkload(n_sessions=20, turns_per_session=3, arrival_rate=0.5,
                    seed=1).write_jsonl(str(path))
    return path


def _options(**overrides) -> ReplayOptions:
    base = {"policies": "round-robin,session-sticky", "replicas": "1-3", "seeds": 2,
            "profile": PROFILE, "cost_model": "default"}
    return ReplayOptions(**{**base, **overrides})


def test_the_service_and_the_command_line_produce_the_same_report(trace, tmp_path):
    report = replay(trace, _options())
    out = tmp_path / "r.json"
    assert main(["replay", str(trace), "--policies", "round-robin,session-sticky",
                 "--replicas", "1-3", "--seeds", "2", "--profile", PROFILE,
                 "--cost-model", "default", "--format", "json", "--out", str(out)]) == 0
    written = json.loads(out.read_text())
    # The command adds the sentences that qualify the answer, and the version that made it.
    notes = [{"text": n.text, "warning": n.warning}
             for n in recommendation_notes(report.as_dict())]
    assert written.pop("notes") == notes and notes
    assert written.pop("version") == kv_routing_sim.__version__
    assert written == json.loads(json.dumps(report.as_dict()))


def test_progress_is_reported_after_every_run_of_every_stage(trace):
    calls = []
    report = replay(trace, _options(), progress=lambda *c: calls.append(c))
    sweep_calls = [c for c in calls if c[0] == "sweep"]
    assert sweep_calls == [("sweep", done, 12) for done in range(13)]
    if report.edge is not None:
        assert calls[-1] == ("edge", 2, 2)


@pytest.mark.parametrize(("overrides", "message"), [
    ({"replicas": "two"}, "could not parse replicas"),
    ({"replicas": "0-2"}, "positive integers"),
    ({"policies": "nope"}, "unknown policy 'nope'"),
    ({"replicas": "1_0"}, "could not parse replicas"),
    ({"replicas": "１-２"}, "could not parse replicas"),
    ({"seeds": 0}, "seeds must be from 1 to 1,000"),
    ({"seeds": 1001}, "seeds must be from 1 to 1,000"),
    ({"block_size": 32}, "does not match the profile"),
    ({"trace_format": "csv"}, "unknown trace format"),
    ({"profile": "no-such-profile"}, "could not read profile"),
    ({"ttft_slo_ms": 0}, "first-token limit"),
    ({"gpu_price_per_hour_usd": -1}, "GPU price"),
    ({"policies": ""}, "choose at least one routing policy"),
    ({"policies": " , "}, "choose at least one routing policy"),
    ({"replicas": "1-99999999999999"}, "99,999,999,999,999 replica counts. Ask for at most 1,024"),
    ({"replicas": ",".join(["1"] * 1025)}, "Ask for at most 1,024"),
    ({"ttft_slo_ms": float("nan")}, "first-token limit"),
    ({"ttft_slo_ms": float("inf")}, "first-token limit"),
    ({"gpu_price_per_hour_usd": float("nan")}, "GPU price"),
    ({"tpot_slo_ms": -1}, "per-token limit"),
    ({"tpot_slo_ms": float("nan")}, "per-token limit"),
    # The limits are checked without a cost model too, where they would have no effect.
    ({"cost_model": None, "ttft_slo_ms": float("nan")}, "first-token limit"),
    ({"cost_model": None, "gpu_price_per_hour_usd": 0}, "GPU price"),
    ({"cost_model": None, "tpot_slo_ms": float("inf")}, "per-token limit"),
    ({"token_scale": 0.5}, "works only with the agentx, bailian and mooncake formats"),
])
def test_invalid_options_raise_a_config_error(trace, overrides, message):
    with pytest.raises(ConfigError, match=message):
        replay(trace, _options(**overrides))


def test_a_missing_trace_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="could not read trace"):
        replay(tmp_path / "missing.jsonl", _options())


def test_the_gpu_price_scales_the_cost_and_nothing_else(trace):
    base = replay(trace, _options(edge_check=False))
    doubled = replay(trace, _options(edge_check=False, gpu_price_per_hour_usd=2 * T4_PRICE_USD))

    def without_cost(point):
        return {k: v for k, v in point.items() if k != "inr_per_1k_requests"}

    for a, b in zip(base.points, doubled.points, strict=True):
        assert without_cost(a) == without_cost(b)
        if a["inr_per_1k_requests"] is not None:
            assert b["inr_per_1k_requests"] == pytest.approx(2 * a["inr_per_1k_requests"],
                                                             rel=1e-3)


def test_a_first_token_limit_replaces_the_cost_models(trace):
    tight = replay(trace, _options(edge_check=False, tpot_slo_ms=0, ttft_slo_ms=1))
    loose = replay(trace, _options(edge_check=False, tpot_slo_ms=0, ttft_slo_ms=600_000))
    assert not any(p["meets_slo"] for p in tight.points)
    assert all(p["meets_slo"] for p in loose.points)
    assert "set with `--ttft-slo-ms`" in tight.slo


def _long_trace(tmp_path, prompt=30_000, output=100):
    """Three requests. The last needs 30,100 tokens, and the shipped T4 profile holds 24,576."""
    rows = [{"request_id": f"r{i}", "timestamp": i, "prompt_token_ids": list(range(n)),
             "num_generated_tokens": out} for i, (n, out) in
            enumerate([(64, 8), (128, 8), (prompt, output)])]
    path = tmp_path / "long.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_a_request_too_long_for_the_profile_is_refused_before_the_sweep(tmp_path):
    with pytest.raises(ConfigError) as caught:
        replay(_long_trace(tmp_path), _options())
    assert str(caught.value) == (
        "1 of 3 requests needs more KV cache than one replica of this profile holds. The longest "
        "needs 30,100 tokens (prompt and answer), and a replica holds 24,576. vLLM would not "
        "start with a context this long on this GPU. Use a profile measured with more KV cache.")
    # The same request from a reader that can scale tokens points to --token-scale as well.
    rows = [{"timestamp": 0, "input_length": 30_000, "output_length": 100,
             "hash_ids": list(range(59))}]
    moon = tmp_path / "m.jsonl"
    moon.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ConfigError, match=r"or read the trace with a smaller --token-scale\.$"):
        replay(moon, _options(trace_format="mooncake"))
    # At 1/16 it fits: 1,875 + 6 tokens.
    report = replay(moon, _options(trace_format="mooncake", token_scale=1 / 16, replicas="1",
                                   seeds=1, edge_check=False))
    assert report.trace["scaling"] == {"token_scale": 0.0625}


def test_a_too_long_request_is_an_error_line_on_the_page_and_the_command_line(tmp_path):
    long = _long_trace(tmp_path)
    page = browser.run({"traffic": {"source": "file", "path": str(long), "format": "vllm-jsonl"},
                        "profile": {"source": "shipped"}, "policies": "round-robin",
                        "replicas": "1", "seeds": 1}, work_dir=tmp_path)
    assert page["error"].startswith("1 of 3 requests needs more KV cache")
    done = subprocess.run([sys.executable, "-m", "kv_routing_sim.cli", "replay", str(long),
                           "--profile", PROFILE, "--replicas", "1", "--seeds", "1"],
                          capture_output=True, text=True, check=False)
    assert done.returncode == 1
    assert done.stderr.startswith("error: 1 of 3 requests needs more KV cache")
    assert "Traceback" not in done.stderr


def test_a_compressed_trace_that_ends_early_is_a_config_error(trace, tmp_path):
    whole = gzip.compress(trace.read_bytes())
    cut = tmp_path / "cut.jsonl.gz"
    cut.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(ConfigError, match=r"could not read trace .*cut\.jsonl\.gz'?: the file ends "
                                          "early"):
        replay(cut, _options())


def test_requests_with_one_id_are_renamed_and_the_replay_completes(tmp_path):
    rows = [{"request_id": "same", "timestamp": i * 0.5, "prompt_token_ids": list(range(64)),
             "num_generated_tokens": 8} for i in range(6)]
    path = tmp_path / "dup.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = replay(path, _options(replicas="1-2", seeds=1, edge_check=False))
    assert report.trace["renamed_duplicate_ids"] == 5
    assert report.trace["requests"] == 6 and len(report.points) == 4


def test_an_agentx_replay_says_its_tokens_were_scaled(tmp_path):
    session = {"id": "s", "models": ["m"], "requests": [
        {"t": float(i), "type": "n", "model": "m", "in": 1024 + 64 * i, "out": 64,
         "hash_ids": list(range(16 + i)), "api_time": 1.0} for i in range(4)]}
    path = tmp_path / "agentx.jsonl"
    path.write_text(json.dumps(session) + "\n")
    report = replay(path, _options(trace_format="agentx", replicas="1", seeds=1,
                                   edge_check=False))
    assert report.trace["scaling"] == {"token_scale": 0.03125, "concurrency": 32,
                                       "stagger_s": 600.0}
    (note,) = [n for n in recommendation_notes(report.as_dict()) if "scaled" in n.text]
    assert note.warning
    assert note.text == (
        "Token counts were scaled by 1/32 when the trace was read: the AgentX reader's default, "
        "so that it fits a T4. With 16-token blocks the largest scale is 1/4 (--token-scale "
        "0.25). The trace at its recorded size needs a profile with 64-token blocks.")
    larger = replay(path, _options(trace_format="agentx", replicas="1", seeds=1,
                                   edge_check=False, token_scale=0.25))
    assert larger.trace["scaling"]["token_scale"] == 0.25
    with pytest.raises(ConfigError, match="does not divide a 16-token block"):
        replay(path, _options(trace_format="agentx", token_scale=1.0))


# A second review before release 0.2.0.


@pytest.mark.parametrize(("overrides", "message"), [
    ({"replicas": "3000"}, "asks for a fleet of 3,000. The largest fleet is 1,024 replicas"),
    ({"replicas": "1,2,300000"}, "The largest fleet is 1,024 replicas"),
    ({"trace_format": "agentx", "token_scale": 1e-320}, "--token-scale must be a number from"),
    ({"trace_format": "mooncake", "token_scale": 20000.0}, "--token-scale must be a number from"),
    ({"trace_format": "bailian", "token_scale": float("inf")}, "--token-scale must be a number"),
])
def test_sizes_given_as_input_are_bounded(trace, overrides, message):
    """A fleet of 300,000 or a token scale of 1e-320 would end in a MemoryError or a traceback."""
    with pytest.raises(ConfigError, match=message):
        replay(trace, _options(**overrides))


def test_a_log_in_milliseconds_is_a_config_error(tmp_path):
    rows = [{"request_id": f"r{i}", "timestamp": 1_795_000_000_000 + 250 * i,
             "prompt_token_ids": list(range(64)), "num_generated_tokens": 8} for i in range(6)]
    path = tmp_path / "ms.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ConfigError, match="too large to be seconds.*divide them by 1,000"):
        replay(path, _options())


def test_skipped_records_are_said_next_to_the_answer(tmp_path):
    """A log that lost two thirds of its lines is replayed at a third of its load. The trace's
    statistics said so before, at the end of the report. Now the recommendation says it too."""
    full = {"timestamp": 0.0, "prompt_token_ids": list(range(64)), "num_generated_tokens": 8}
    rows = [{**full, "request_id": f"r{i}", "timestamp": float(i)} for i in range(6)]
    rows += [{"request_id": f"x{i}", "timestamp": float(i), "prompt_token_ids": list(range(64))}
             for i in range(12)]
    path = tmp_path / "thin.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = replay(path, _options(replicas="1", seeds=1, edge_check=False, spread=False))
    notes = [n for n in recommendation_notes(report.as_dict()) if n.text.startswith("Skipped")]
    assert len(notes) == 1 and notes[0].warning
    assert "12 of the log's records were not used (12 no_output_length)" in notes[0].text
    assert "for the 6 requests that were read" in notes[0].text


def test_the_notes_say_what_the_reader_assumed():
    """`max_tokens` in place of an answer length, and sessions that shared an id."""
    report = {"recommendation": {}, "trace": {
        "requests": 60, "skipped_lines": 0, "skip_reasons": {},
        "assumed": {"max_tokens_as_output_length": 40, "repeated_session_id_renamed": 3}}}
    notes = recommendation_notes(report)
    assert [n.warning for n in notes] == [True, True]
    assert "40 of 60 requests had no answer length" in notes[0].text
    assert "`max_tokens` limit was used" in notes[0].text
    assert "3 sessions had an id that an earlier session already had" in notes[1].text
    # A clean trace adds nothing.
    assert recommendation_notes({"recommendation": {}, "trace": {"requests": 5}}) == []


def test_a_copy_of_a_shipped_profile_keeps_its_measured_range(tmp_path):
    """The same profile by name and by path must warn alike about prompts outside its range."""
    from kv_routing_sim import data
    from kv_routing_sim.profiles import longest_prompt_measured

    copy = tmp_path / "copy.json"
    copy.write_text(data.profiles()[PROFILE].read_text(encoding="utf-8"), encoding="utf-8")
    assert longest_prompt_measured(copy) == longest_prompt_measured(PROFILE) is not None
    # A profile that only looks like it says nothing.
    other = json.loads(copy.read_text())
    other["decode_base_s"] *= 2
    copy.write_text(json.dumps(other))
    assert longest_prompt_measured(copy) is None


def test_a_profile_file_must_say_calibrated_as_true_or_false(tmp_path, trace):
    from kv_routing_sim import data

    raw = json.loads(data.profiles()[PROFILE].read_text(encoding="utf-8"))
    path = tmp_path / "p.json"
    path.write_text(json.dumps({**raw, "calibrated": "false"}))
    with pytest.raises(ConfigError, match="calibrated must be true or false, got 'false'"):
        replay(trace, _options(profile=str(path)))
    # A byte-order mark in front of a good profile is no reason to refuse it.
    path.write_text("﻿" + json.dumps(raw), encoding="utf-8")
    report = replay(trace, _options(profile=str(path), replicas="1", seeds=1, edge_check=False,
                                    spread=False))
    assert report.calibrated is True


@pytest.mark.parametrize(("change", "message"), [
    ("usd_to_inr: yes", "fx.usd_to_inr must be a number, got True"),
    ("tpot_p95_ms: 0", ("slo.tpot_p95_ms must be a number above 0, got 0.0. For no per-token "
                        "limit in `kvsim replay`, pass --tpot-slo-ms 0")),
])
def test_a_cost_model_value_that_is_not_what_it_seems_is_refused(tmp_path, trace, change, message):
    """YAML reads `yes` as true, and float(True) is 1.0: a rupee rate of 1. A per-token limit of
    0 would be a limit nothing can meet, while the option `--tpot-slo-ms 0` means no limit."""
    from kv_routing_sim import data

    text = data.cost_model().read_text(encoding="utf-8")
    key = change.split(":")[0]
    lines = [change if line.strip().startswith(f"{key}:") else line for line in text.splitlines()]
    if key == "tpot_p95_ms":
        at = next(i for i, line in enumerate(lines) if line.strip().startswith("ttft_p95_ms:"))
        indent = lines[at][: len(lines[at]) - len(lines[at].lstrip())]
        lines.insert(at + 1, indent + change)
    else:
        lines = [(line[: len(line) - len(line.lstrip())] + change)
                 if line.strip().startswith(f"{key}:") else line for line in text.splitlines()]
    path = tmp_path / "cost.yaml"
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ConfigError, match=message):
        replay(trace, _options(cost_model=str(path)))


def test_a_profile_with_far_too_many_blocks_is_refused_before_it_fills_the_memory(tmp_path, trace):
    """Every replica keeps its whole cache in memory. 200 million blocks would be 30 GB."""
    from kv_routing_sim import data

    raw = json.loads(data.profiles()[PROFILE].read_text(encoding="utf-8"))
    path = tmp_path / "huge.json"
    path.write_text(json.dumps({**raw, "kv_cache_blocks": 200_000_000}))
    with pytest.raises(ConfigError, match="200,000,000 blocks to keep in memory. The most is"):
        replay(trace, _options(profile=str(path), replicas="1"))



# A third review, after release 0.2.0, from the installed package.

FAST = {"replicas": "1-2", "seeds": 1, "edge_check": False, "spread": False}


def _log(tmp_path, rows, name="log.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _row(i, *, session="keep", ts=None, **extra):
    row = {"request_id": f"r{i}", "timestamp": float(i if ts is None else ts),
           "prompt_token_ids": list(range(1000 + 7 * i, 1400 + 7 * i)),
           "num_generated_tokens": 8, **extra}
    if session == "keep":
        row["session_id"] = f"s{i // 3}"
    elif session is not None:
        row["session_id"] = session
    return row


def _notes(report, start):
    return [n for n in recommendation_notes(report.as_dict()) if n.text.startswith(start)]


def test_the_report_says_what_traffic_it_read(tmp_path, trace):
    """Requests, sessions, time span and tokens, in words a user can hold against the log. A
    log in the wrong time unit shows here first."""
    report = replay(trace, _options(**FAST))
    assert report.trace["traffic"] == {
        "sessions": 20, "requests_without_session_id": 0, "largest_session": 3,
        "largest_session_id": report.trace["traffic"]["largest_session_id"],
        "median_session": 3, "answers_of_zero_tokens": 0,
        "same_as_an_earlier_request": 0,
        "at_a_shared_arrival_time": 0, "times_in_whole_seconds": False,
        "duration_s": report.trace["traffic"]["duration_s"],
        "prompt_tokens": report.trace["traffic"]["prompt_tokens"], "output_tokens": 60 * 120}
    (line,) = _notes(report, "Traffic read")
    assert not line.warning
    # It is the first sentence under the answer, and the fields it was read from are the second.
    first, second = recommendation_notes(report.as_dict())[:2]
    assert first == line and second.text == (
        "Fields read: the time from `timestamp`, the prompt from `prompt_token_ids`, the "
        "answer's length from `num_generated_tokens`, the session from `session_id`.")
    assert line.text.startswith("Traffic read: 60 requests in 20 sessions over ")
    assert f"with {report.trace['traffic']['prompt_tokens']:,} prompt tokens and 7,200 answer " \
        "tokens." in line.text
    assert "requests per second)" in line.text
    # The same kind of requests an hour apart: the sentence names the span in hours.
    slow = replay(_log(tmp_path, [_row(i, ts=3600 * i) for i in range(12)]), _options(**FAST))
    assert "12 requests in 4 sessions over 11.0 hours (1.1 requests per hour)" in _notes(
        slow, "Traffic read")[0].text


def test_a_log_without_session_ids_says_so_next_to_the_answer(tmp_path):
    """Without session ids `session-sticky` routes like `least-loaded`, row for row, and the
    report named it as its pick without a word."""
    path = _log(tmp_path, [_row(i, session=None) for i in range(30)])
    report = replay(path, _options(policies="least-loaded,session-sticky", **FAST))
    (note,) = _notes(report, "Sessions")
    assert note.warning and "no request in this log has a session id" in note.text
    assert "`session-sticky` then routes like `least-loaded`" in note.text
    rows = {(p["policy"], p["n_replicas"]): {k: v for k, v in p.items() if k != "policy"}
            for p in report.points}
    for n in (1, 2):
        assert rows[("session-sticky", n)] == rows[("least-loaded", n)]
    assert "30 requests in 30 sessions" in _notes(report, "Traffic read")[0].text
    # When that policy is the pick, the headline says what it is here.
    from kv_routing_sim.report import render_markdown

    alone = replay(path, _options(policies="session-sticky", **FAST))
    markdown = render_markdown(alone.as_dict())
    assert "**session-sticky (here the same as least-loaded: no session in the log has a " \
        "second request) on " in markdown
    assert " replicas** — " in markdown or " 1 replica** — " in markdown


def test_one_session_id_for_every_request_and_ids_on_only_some_are_said(tmp_path):
    same = replay(_log(tmp_path, [_row(i, session="api-key-1") for i in range(12)], "same.jsonl"),
                  _options(**FAST))
    (note,) = _notes(same, "Sessions")
    assert note.warning and "all 12 requests have the same session id" in note.text
    # An empty id is a missing id, not one session that every request is in.
    empty = replay(_log(tmp_path, [_row(i, session=" ") for i in range(12)], "empty.jsonl"),
                   _options(**FAST))
    assert "no request in this log has a session id" in _notes(empty, "Sessions")[0].text
    some = replay(_log(tmp_path, [_row(i, session=None if i % 4 else "keep") for i in range(12)],
                       "some.jsonl"), _options(**FAST))
    (note,) = _notes(some, "Sessions")
    assert note.warning and "9 of 12 requests have no session id" in note.text
    # A log with sessions has nothing to say.
    assert not _notes(replay(_log(tmp_path, [_row(i) for i in range(12)]), _options(**FAST)),
                      "Sessions")


def test_a_log_held_twice_is_said_next_to_the_answer(tmp_path):
    rows = [_row(i) for i in range(12)]
    report = replay(_log(tmp_path, rows + rows), _options(**FAST))
    (note,) = _notes(report, "Repeated requests")
    assert note.warning and "12 requests are the same as an earlier one in session, prompt " \
        "and answer length, within a second of it" in note.text
    assert "the same requests twice" in note.text
    assert not _notes(report, "Request ids")  # one sentence for one fact
    # Without request ids nothing was renamed, and nothing was said. The content says it now.
    bare = [{k: v for k, v in row.items() if k != "request_id"} for row in rows]
    report = replay(_log(tmp_path, bare + bare, "bare.jsonl"), _options(**FAST))
    assert "12 requests are the same as an earlier one" in _notes(
        report, "Repeated requests")[0].text
    # The same id on requests that differ is said as before.
    other = [{**row, "timestamp": row["timestamp"] + 100} for row in rows]
    report = replay(_log(tmp_path, rows + other, "ids.jsonl"), _options(**FAST))
    assert "12 requests had an id that an earlier request already had" in _notes(
        report, "Request ids")[0].text


def test_a_clock_in_whole_seconds_is_said_next_to_the_answer(tmp_path):
    """Requests on one time are replayed as one burst, in the file's order. With a clock in whole
    seconds that is most of a busy log, and the file's order then decides the hit rates."""
    rows = [_row(i, ts=i // 4) for i in range(24)]          # four requests on every second
    report = replay(_log(tmp_path, rows), _options(**FAST))
    assert report.trace["traffic"]["at_a_shared_arrival_time"] == 24
    assert report.trace["traffic"]["times_in_whole_seconds"] is True
    (note,) = _notes(report, "Arrival times")
    assert note.warning and note.text.startswith(
        "Arrival times: 24 of 24 requests have the same arrival time as another request (the "
        "log's times are whole seconds). Requests with one time are replayed at the same "
        "instant, in the file's order.")
    assert "A log with finer times gives a better answer." in note.text
    # Times that are not whole seconds: the same sentence, without the guess at the clock.
    halves = [_row(i, ts=(i // 4) / 2) for i in range(24)]
    report = replay(_log(tmp_path, halves, "halves.jsonl"), _options(**FAST))
    assert "another request. Requests with one time" in _notes(report, "Arrival times")[0].text
    # One pair in a log of 24 is under a tenth, and a log on a clock that separates its requests
    # has none: nothing is said.
    pair = [_row(i, ts=0 if i == 1 else i) for i in range(24)]
    report = replay(_log(tmp_path, pair, "pair.jsonl"), _options(**FAST))
    assert report.trace["traffic"]["at_a_shared_arrival_time"] == 2
    assert not _notes(report, "Arrival times")
    report = replay(_log(tmp_path, [_row(i) for i in range(24)], "apart.jsonl"), _options(**FAST))
    assert not _notes(report, "Arrival times")
    # A log held twice is one fact, and it has its own sentence.
    apart = [_row(i) for i in range(12)]
    report = replay(_log(tmp_path, apart + apart, "twice.jsonl"), _options(**FAST))
    assert report.trace["traffic"]["at_a_shared_arrival_time"] == 0
    assert _notes(report, "Repeated requests") and not _notes(report, "Arrival times")


def test_text_prompts_and_a_count_beside_token_ids_are_said(tmp_path):
    text = " ".join(f"word{i % 31}" for i in range(500))
    def chat_log(count, name):
        return _log(tmp_path, [{"id": f"q{i}", "created": float(i), "session_id": "s", "usage": {
            "prompt_tokens": count, "completion_tokens": 8},
            "messages": [{"role": "user", "content": text}]} for i in range(6)], name)

    report = replay(chat_log(1500, "text.jsonl"), _options(trace_format="openai-log", **FAST))
    (note,) = _notes(report, "Prompt text")
    assert note.warning
    assert "6 of 6 requests gave their prompt as text, not as token ids" in note.text
    assert "The log's own token counts are 1.79 times the stand-ins, so each stand-in was " \
        "counted as 1.79 tokens and the prompt lengths add up to the log's own total." \
        in note.text
    assert note.text.endswith(" With token ids the prompts are read exactly.")
    assert "is unusual for text" not in note.text
    assert report.trace["traffic"]["prompt_tokens"] == pytest.approx(9000, abs=6)
    # Every repeat of the prompt is found whole: five of six prompts are hits.
    assert report.points[0]["hit_rate"] == pytest.approx(5 / 6, abs=0.01)
    # Four times the text is more than a tokenizer explains, and the report says to check the log.
    report = replay(chat_log(3400, "far.jsonl"), _options(trace_format="openai-log", **FAST))
    assert "A ratio like this is unusual for text: check that the log holds the whole" in _notes(
        report, "Prompt text")[0].text

    rows = [_row(i, num_prompt_tokens=999) for i in range(6)]
    report = replay(_log(tmp_path, rows, "ids.jsonl"), _options(**FAST))
    (note,) = _notes(report, "Prompt lengths")
    assert note.warning and "6 requests give a prompt-token count" in note.text
    assert report.trace["traffic"]["prompt_tokens"] == 6 * 400


def test_answers_of_one_token_have_no_time_per_token_and_the_report_says_so(tmp_path):
    report = replay(_log(tmp_path, [_row(i, num_generated_tokens=1) for i in range(12)]),
                    _options(**FAST))
    assert "and p95 time per output token ≤ 100 ms" in report.slo
    (note,) = _notes(report, "Time per output token")
    assert note.warning and "no request here has more than one output token" in note.text
    assert not _notes(replay(_log(tmp_path, [_row(i) for i in range(12)]), _options(**FAST)),
                      "Time per output token")


def _cost_file(tmp_path, *, tpot=None, gpus=1, price=T4_PRICE_USD, name="cost.yaml"):
    from kv_routing_sim import data

    text = data.cost_model().read_text(encoding="utf-8")
    text = text.replace("gpus_per_instance: 1", f"gpus_per_instance: {gpus}")
    text = text.replace("price_per_hour_usd: 0.526", f"price_per_hour_usd: {price}")
    if tpot is not None:
        text = text.replace("  ttft_p95_ms: 2000\n",
                            f"  ttft_p95_ms: 2000\n  tpot_p95_ms: {tpot}\n")
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_the_per_token_option_replaces_the_cost_models_limit(trace, tmp_path):
    """`--tpot-slo-ms 0` was ignored when the cost model set a per-token limit of its own, though
    the help said that 0 turns that half off. An option now replaces the file's, as the
    first-token option always did."""
    cost = _cost_file(tmp_path, tpot=100)
    kept = replay(trace, _options(cost_model=cost, **FAST))
    assert "and p95 time per output token ≤ 100 ms." in kept.slo
    assert "this command's" not in kept.slo and "set with" not in kept.slo
    assert kept.targets["tpot_p95_ms"] == 100.0

    off = replay(trace, _options(cost_model=cost, tpot_slo_ms=0, **FAST))
    assert "shown but not part of it" in off.slo
    assert "The cost model's own limit of 100 ms per token was turned off by that option." \
        in off.slo
    assert off.targets["tpot_p95_ms"] is None
    assert all(p["meets_slo"] == (p["p95_ttft_ms"] <= 2000) for p in off.points)

    looser = replay(trace, _options(cost_model=cost, tpot_slo_ms=250, **FAST))
    assert "and p95 time per output token ≤ 250 ms." in looser.slo
    assert "set with `--tpot-slo-ms`. It replaces the cost model's 100 ms." in looser.slo

    same = replay(trace, _options(cost_model=cost, tpot_slo_ms=100, **FAST))
    assert same.slo == kept.slo  # an option that repeats the file changes nothing and names nothing

    # Without a limit in the file, the command's default stands in, as before.
    default = replay(trace, _options(**FAST))
    assert "The per-token limit is this command's" in default.slo
    assert default.targets["tpot_p95_ms"] == 100.0


def test_a_four_gpu_instance_is_charged_as_instances_not_as_replicas(trace, tmp_path):
    """A g4dn.12xlarge holds four T4s at $3.912 an hour. It was charged $3.912 for each replica."""
    one = replay(trace, _options(replicas="1-5", policies="round-robin", seeds=1,
                                 edge_check=False, spread=False, tpot_slo_ms=0))
    four = replay(trace, _options(cost_model=_cost_file(tmp_path, gpus=4, price=4 * T4_PRICE_USD),
                                  replicas="1-5", policies="round-robin", seeds=1,
                                  edge_check=False, spread=False, tpot_slo_ms=0))
    for a, b in zip(one.points, four.points, strict=True):
        n = a["n_replicas"]
        instances = -(-n // 4)
        # Four times the price for each instance, where the one-GPU model pays for n GPUs.
        assert b["inr_per_1k_requests"] == pytest.approx(
            a["inr_per_1k_requests"] * 4 * instances / n, rel=1e-3)
    assert "One instance holds 4 GPUs and is paid for whole" in four.cost
    assert "paid for whole" not in one.cost
    assert one.cost == ("Cost: rupees per 1,000 requests that met the SLO, at $0.526 an hour for "
                        "one g4dn.xlarge and ₹95.87 a dollar.")
    assert four.targets["gpus_per_instance"] == 4
    # A price given as an option is the price of one GPU.
    priced = replay(trace, _options(cost_model=_cost_file(tmp_path, gpus=4, price=3.912),
                                    gpu_price_per_hour_usd=T4_PRICE_USD, replicas="1-5",
                                    policies="round-robin", seeds=1, edge_check=False,
                                    spread=False, tpot_slo_ms=0))
    assert [p["inr_per_1k_requests"] for p in priced.points] == \
        [p["inr_per_1k_requests"] for p in one.points]


def test_smetric_local_routes_for_the_runs_own_first_token_target(trace):
    """Its deadline stayed 2 s whatever `--ttft-slo-ms` said."""
    from kv_routing_sim.eval.cost import CostModel
    from kv_routing_sim.service import apply_overrides, policy_options

    cost, _, _ = apply_overrides(CostModel.from_yaml("default"), ttft_slo_ms=500)
    assert policy_options(["round-robin", "smetric-local"], cost) == {
        "smetric-local": {"ttft_slo_s": 0.5}}
    assert policy_options(["round-robin"], cost) == {}
    assert policy_options(["smetric-local"], None) == {}
    # At the default target the option is the policy's own default, so nothing moves.
    with_target = replay(trace, _options(policies="smetric-local", **FAST))
    from kv_routing_sim.eval.sweep import sweep
    from kv_routing_sim.service import load_profile, read_trace

    requests, info = read_trace(trace, "vllm-jsonl", 16)
    points, _ = sweep(requests, policies=["smetric-local"], replica_counts=[1, 2], seeds=(0,),
                      profile=load_profile(PROFILE), trace_info=info)
    assert [p["hit_rate"] for p in with_target.points] == [round(p.hit_rate, 6) for p in points]


def test_a_length_taken_from_max_tokens_is_named_when_it_makes_a_request_too_long(tmp_path):
    rows = [{"request_id": f"r{i}", "timestamp": i, "prompt_token_ids": list(range(64)),
             "max_tokens": 100_000} for i in range(3)]
    with pytest.raises(ConfigError) as caught:
        replay(_log(tmp_path, rows), _options())
    assert "3 requests have no answer length in the log, so their `max_tokens` limit was used " \
        "as the length" in str(caught.value)


def test_a_file_with_nothing_usable_says_why_in_words(tmp_path):
    """The message held a Python dict: (2 line(s) skipped: {'json_decode_error': 2})."""
    path = tmp_path / "bad.jsonl"
    path.write_text("not json\nalso not\n")
    with pytest.raises(ConfigError) as caught:
        replay(path, _options())
    assert str(caught.value) == (
        f"no usable requests in {str(path)!r}: all 2 records were skipped (2 "
        "json_decode_error). It was read as a vllm-jsonl log. If it is another kind, choose that "
        "format: agentx, bailian, mooncake, openai-log (`--format-in` on the command line).")
    path.write_text("\n\n")
    with pytest.raises(ConfigError, match="the file has no records"):
        replay(path, _options())


def test_a_profile_measured_but_not_calibrated_says_that_and_not_unmeasured(trace, tmp_path):
    """A profile that `kvsim calibrate` wrote as not calibrated was called one for which "no
    live engine has been measured"."""
    from kv_routing_sim import data

    raw = json.loads(data.profiles()[PROFILE].read_text(encoding="utf-8"))
    path = tmp_path / "p.json"
    path.write_text(json.dumps({**raw, "calibrated": False}))
    report = replay(trace, _options(profile=str(path), **FAST))
    assert report.recommendation["WARNING"].startswith("NOT CALIBRATED. This profile's timings "
                                                       "were measured on a live engine")
    guess = replay(trace, _options(profile=None, **FAST))
    assert guess.recommendation["WARNING"].startswith("UNCALIBRATED.")


def test_replica_counts_are_run_once_each_and_in_rising_order():
    from kv_routing_sim.service import parse_replicas

    assert parse_replicas("4,2,2,+3") == [2, 3, 4]
    assert parse_replicas(" 1 - 3 ") == [1, 2, 3]
    assert parse_replicas("2,") == [2]


def test_a_target_or_a_price_without_a_cost_model_is_refused(trace):
    """Without a cost model no target is applied. An option for one was dropped without a word."""
    for option in ({"ttft_slo_ms": 500}, {"tpot_slo_ms": 50}, {"tpot_slo_ms": 0},
                   {"gpu_price_per_hour_usd": 2.5}):
        with pytest.raises(ConfigError, match="needs a cost model to apply to. Add `--cost-model "
                                              "default`"):
            replay(trace, _options(cost_model=None, **option, **FAST))
    bare = replay(trace, _options(cost_model=None, **FAST))
    assert bare.slo is None and bare.targets is None


def test_the_command_can_run_the_load_weight_that_the_registered_tests_chose(tmp_path):
    """The README's tables report balanced prefix-affinity with a load weight of 16, and the
    command could only run a weight of 1. With the weight in the policy's name, the command
    gives the stored grid's own counts for the headline cell: 10 T4s, and 5 for session-sticky."""
    import pathlib

    import yaml

    repo = pathlib.Path(__file__).resolve().parents[1]
    p5 = yaml.safe_load((repo / "configs" / "phase5_crossover.yaml").read_text(encoding="utf-8"))
    stored = json.loads((repo / "artifacts" / "results" / "h2b_c2" / "h2b_c2.json").read_text())
    want = stored["required_replicas"]["1"]["2"]
    assert (want["session-sticky"], want["radix-affinity-balanced@16"]) == (5, 10)
    spec = {**p5["session_shape"], "prefix_sharing_ratio": p5["h2b"]["sharing"],
            "n_shared_prefixes": 1, "prefix_zipf_s": p5["h2b"]["prefix_zipf_s"]}
    path = tmp_path / "cell.jsonl"
    AgenticWorkload(**spec, arrival_rate=2.0).write_jsonl(str(path))
    report = replay(path, _options(
        policies="session-sticky, Radix-Affinity-Balanced@16.0", replicas="4,5,9,10", seeds=3,
        tpot_slo_ms=0, edge_check=False, spread=False))
    fewest = {}
    for point in report.points:
        if point["meets_slo"]:
            fewest.setdefault(point["policy"], point["n_replicas"])
    assert fewest == {"session-sticky": 5, "radix-affinity-balanced@16": 10}
    assert report.recommendation["recommended"]["policy"] == "session-sticky"
    # The weight changes the policy: with its own weight of 1 it does not hold on 10.
    plain = replay(path, _options(policies="radix-affinity-balanced", replicas="10", seeds=3,
                                  tpot_slo_ms=0, edge_check=False, spread=False))
    assert plain.points[0]["meets_slo"] is False
    assert plain.points[0]["hit_rate"] != next(
        p["hit_rate"] for p in report.points
        if (p["policy"], p["n_replicas"]) == ("radix-affinity-balanced@16", 10))


def test_a_weighted_policy_goes_through_the_spread_and_the_edge_check_under_its_label(trace):
    import pathlib

    c4 = (pathlib.Path(__file__).resolve().parents[1] / "artifacts" / "results" / "c4_kaggle_t4"
          / "calibrated_profile_seed0.json")
    report = replay(trace, _options(policies="radix-affinity-balanced@16", replicas="1-3",
                                    seeds=1, profile=str(c4), tpot_slo_ms=0))
    assert {p["policy"] for p in report.points} == {"radix-affinity-balanced@16"}
    assert list(report.replica_spread["replicas"]) == ["radix-affinity-balanced@16"]
    assert report.edge is None or report.edge["policy"] == "radix-affinity-balanced@16"
    page = browser.run({"traffic": {"source": "generate", "sessions": 12, "turns": 2,
                                    "rate": 1, "sharing": 0.6, "seed": 0},
                        "profile": {"source": "shipped"}, "replicas": "1-2", "seeds": 1,
                        "policies": "session-sticky,radix-affinity-balanced@16",
                        "tpot_slo_ms": 100, "edge_check": False, "spread": False},
                       work_dir=pathlib.Path(str(trace)).parent / "page_weight")
    assert "error" not in page
    assert "--policies session-sticky,radix-affinity-balanced@16" in page["command"]


# The check of release 0.2.1, first round.


def test_a_session_id_that_is_new_on_every_request_is_said(tmp_path):
    """A request id written into `session_id` gave the answer of a log with no sessions, and no
    warning: every "session" had one request."""
    rows = [_row(i, session=f"trace-{i}") for i in range(12)]
    report = replay(_log(tmp_path, rows), _options(policies="least-loaded,session-sticky", **FAST))
    (note,) = _notes(report, "Sessions")
    assert note.warning and "each of the 12 requests has a session id of its own" in note.text
    by_policy = {(p["policy"], p["n_replicas"]): {k: v for k, v in p.items() if k != "policy"}
                 for p in report.points}
    assert by_policy[("session-sticky", 2)] == by_policy[("least-loaded", 2)]
    assert report.trace["traffic"]["largest_session"] == 1


def _mooncake(tmp_path, users=6, turns=3):
    """Users who each send `turns` requests behind one shared 512-token prompt."""
    rows = []
    for user in range(users):
        for turn in range(turns):
            rows.append({"timestamp": 1000 * (user * 7 + turn * 50),
                         "input_length": 512 * (turn + 2), "output_length": 8,
                         "hash_ids": [1, *(1000 * (user + 1) + k for k in range(turn + 1))]})
    return _log(tmp_path, rows, "moon.jsonl")


def test_sessions_that_a_reader_worked_out_are_said_to_be_worked_out(tmp_path):
    """The Mooncake format has no session id. Its reader infers the sessions by a rule fitted to
    the public trace, and the report showed them as if they had been read."""
    report = replay(_mooncake(tmp_path), _options(trace_format="mooncake", token_scale=1 / 32,
                                                  **FAST))
    assert report.trace["traffic"]["sessions_inferred"] is True
    (note,) = _notes(report, "Sessions")
    assert note.warning and "this trace format has no session ids" in note.text
    assert "On a small file, or on a file of another kind, they can be wrong" in note.text
    assert "that field" not in note.text  # the format has no such field to name


def test_an_agentx_replay_says_that_its_arrival_times_are_the_readers_own(tmp_path):
    sessions = [{"id": f"s{i}", "models": ["m"], "requests": [
        {"t": 0.0, "type": "n", "model": "m", "in": 128, "out": 8, "hash_ids": [i * 10 + 1, 2]},
        {"t": 5.0, "type": "n", "model": "m", "in": 192, "out": 8,
         "hash_ids": [i * 10 + 1, 2, 3]}]} for i in range(4)]
    path = tmp_path / "agentx.jsonl"
    path.write_text("".join(json.dumps(s) + "\n" for s in sessions))
    report = replay(path, _options(trace_format="agentx", **FAST))
    (note,) = _notes(report, "Arrival times")
    assert note.warning and "plays 32 sessions at a time and spreads their starts over 600 s" \
        in note.text


def test_a_log_can_come_through_a_pipe(tmp_path, trace):
    """Some readers read a file twice. A pipe gave them nothing the second time, and the error
    said that the file had no records."""
    import os
    import threading

    text = " ".join(f"word{i % 31}" for i in range(300))
    rows = [{"id": f"q{i}", "created": float(i), "session_id": "s", "usage": {
        "prompt_tokens": 900, "completion_tokens": 8},
        "messages": [{"role": "user", "content": text}]} for i in range(6)]
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    fifo = tmp_path / "pipe.jsonl"
    os.mkfifo(fifo)

    def feed():
        with open(fifo, "wb") as out:
            out.write(data)

    writer = threading.Thread(target=feed)
    writer.start()
    try:
        report = replay(fifo, _options(trace_format="openai-log", **FAST))
    finally:
        writer.join(timeout=10)
    assert report.trace["requests"] == 6
    assert report.trace["prompt_text"]["tokens_per_stand_in_token"] > 1  # so it was read twice


def test_with_several_gpus_in_an_instance_the_pick_is_the_fewest_instances(trace, tmp_path):
    """Replica counts on the same instances cost the same to run. The pick between them was
    made on a rupee gap under 1%, and named 7 replicas where 5 met the target on the same two
    instances."""
    from kv_routing_sim.eval.pareto import Point
    from kv_routing_sim.eval.recommend import recommend

    def point(policy, n, inr, meets=True):
        return Point(policy=policy, n_replicas=n, hit_rate=0.8, p95_ttft_ms=900.0,
                     p50_ttft_ms=500.0, inr_per_1k=inr, throughput_rps=1.0, load_imbalance=1.0,
                     meets_slo=meets, calibrated=True)

    points = [point("round-robin", 5, 14.9, meets=False), point("round-robin", 6, 14.44),
              point("round-robin", 8, 14.40), point("session-sticky", 5, 14.418),
              point("session-sticky", 7, 14.40), point("least-loaded", 7, 14.342),
              point("least-loaded", 9, 21.5)]
    whole = recommend(points, gpus_per_instance=4)
    assert (whole.chosen.policy, whole.chosen.n_replicas) == ("session-sticky", 5)
    assert whole.reason.startswith("fewest instances meeting the")
    assert whole.tied_with == ("least-loaded", "round-robin")  # all meet on two instances
    assert (whole.baseline.policy, whole.baseline.n_replicas) == ("round-robin", 6)
    assert whole.replica_delta == -1
    # One GPU per instance: the rule every stored result was made with, unchanged.
    single = recommend(points)
    assert (single.chosen.policy, single.chosen.n_replicas) == ("least-loaded", 7)
    assert single.reason.startswith("cheapest configuration meeting the")
    # `kvsim replay` asks for the smallest fleet with one GPU in an instance too. The rupees
    # count only requests within the SLO, so a larger fleet can show fewer of them.
    fleet = recommend(points, by_fleet=True)
    assert (fleet.chosen.policy, fleet.chosen.n_replicas) == ("session-sticky", 5)
    assert fleet.reason.startswith("fewest replicas meeting the")
    assert fleet.tied_with == ()  # no other policy meets on 5
    assert (fleet.baseline.policy, fleet.baseline.n_replicas) == ("round-robin", 6)

    report = replay(trace, _options(
        cost_model=_cost_file(tmp_path, gpus=4, price=4 * T4_PRICE_USD), replicas="1-6",
        policies="round-robin,session-sticky", seeds=1, edge_check=False, spread=False,
        tpot_slo_ms=0))
    chosen = report.recommendation["recommended"]
    fewest = min(p["n_replicas"] for p in report.points if p["meets_slo"])
    assert chosen["n_replicas"] == fewest
    (note,) = _notes(report, "Instances")
    assert f"{fewest} replica" in note.text and "of 4 GPUs each" in note.text


def test_a_cost_gap_to_a_baseline_that_missed_the_target_is_not_given(trace):
    """The JSON had a cost delta of -20% against round-robin, beside a note that said there was
    no cost to compare with."""
    report = replay(trace, _options(replicas="1", policies="round-robin,session-sticky",
                                    ttft_slo_ms=1, seeds=1, edge_check=False, spread=False))
    assert report.recommendation["baseline"]["meets_slo"] is False
    assert report.recommendation["inr_delta_pct_vs_baseline"] is None
    assert report.recommendation["replica_delta_vs_baseline"] is None
    both = replay(trace, _options(replicas="1-6", policies="round-robin,session-sticky",
                                  tpot_slo_ms=0, seeds=1, edge_check=False, spread=False))
    if both.recommendation["baseline"]["meets_slo"]:
        assert both.recommendation["inr_delta_pct_vs_baseline"] is not None


def test_a_limit_is_printed_as_it_was_given(trace):
    """`--tpot-slo-ms 90.6` was printed as "≤ 91 ms" above a row of 90.8 ms that did not meet it."""
    report = replay(trace, _options(tpot_slo_ms=90.6, ttft_slo_ms=1999.5, **FAST))
    assert "≤ 1,999.5 ms and p95 time per output token ≤ 90.6 ms" in report.slo
    assert replay(trace, _options(**FAST)).slo.startswith(
        "SLO: p95 time to first token ≤ 2,000 ms and p95 time per output token ≤ 100 ms.")


def test_the_report_says_what_the_rupees_were_computed_with(trace):
    """`--gpu-price-usd` left no trace in the Markdown report."""
    from kv_routing_sim.report import render_markdown

    priced = replay(trace, _options(gpu_price_per_hour_usd=2.5, **FAST))
    assert priced.cost == ("Cost: rupees per 1,000 requests that met the SLO, at $2.5 an hour "
                           "for one GPU (`--gpu-price-usd`) and ₹95.87 a dollar.")
    assert priced.cost in render_markdown(priced.as_dict())
    assert priced.targets["sku"] == "one GPU (--gpu-price-usd)"


def test_the_block_size_is_the_profiles_unless_another_is_asked_for(trace):
    """`kvsim calibrate` says "Use it: kvsim replay <trace> --profile X". With a profile of
    32-token blocks that command failed, because the command's own default was 16."""
    assert replay(trace, _options(**FAST)).profile["block_size"] == 16
    with pytest.raises(ConfigError, match="block size 32 does not match the profile's block size "
                                          "16 .*Leave --block-size out"):
        replay(trace, _options(block_size=32, **FAST))


def test_a_measured_profile_that_failed_its_check_says_so_in_every_place(trace, tmp_path):
    """The JSON had "timings are plausible shapes, not measurements" under `profile`, beside
    "timings were measured on a live engine" under `recommendation`, and neither in `notes`."""
    from kv_routing_sim import data

    raw = json.loads(data.profiles()[PROFILE].read_text(encoding="utf-8"))
    path = tmp_path / "p.json"
    path.write_text(json.dumps({**raw, "calibrated": False}))
    report = replay(trace, _options(profile=str(path), **FAST))
    warning = report.recommendation["WARNING"]
    assert report.profile["WARNING"] == warning and warning.startswith("NOT CALIBRATED.")
    assert recommendation_notes(report.as_dict())[-1].text == warning
    guess = replay(trace, _options(profile=None, **FAST))
    assert recommendation_notes(guess.as_dict())[-1].text.startswith("UNCALIBRATED.")


# What the second review found: the pick, and what the report did not say.


def test_the_report_says_when_a_larger_fleet_shows_fewer_rupees():
    """The rupees count only requests within the SLO. Of two fleets that meet it the larger keeps
    a few more, so on forty replicas its figure can be the lower one. The pick is the smaller
    fleet, and the table would seem to say otherwise."""
    def point(n, inr, meets=True):
        return {"policy": "round-robin", "n_replicas": n, "inr_per_1k_requests": inr,
                "meets_slo": meets, "p95_ttft_ms": 900.0, "p95_tpot_ms": 80.0,
                "hit_rate": 0.5, "p50_ttft_ms": 400.0, "load_imbalance": 1.0}

    chosen = point(39, 51.417)
    report = {"recommendation": {"recommended": chosen, "tied_with": []},
              "points": [point(38, 50.1, meets=False), chosen, point(40, 51.727),
                         point(41, 51.360)],
              "targets": {"gpus_per_instance": 1}}
    (note,) = [n for n in recommendation_notes(report) if n.text.startswith("Rupees")]
    assert note.text.startswith("Rupees: round-robin on 41 replicas shows fewer rupees per "
                                "1,000 requests (51.360 against 51.417)")
    assert "The pick is the smallest fleet that meets the SLO." in note.text
    # A fleet that does not meet the SLO, or a smaller one, is no reason for the sentence.
    report["points"] = [point(38, 50.1, meets=False), chosen, point(40, 51.727)]
    assert not [n for n in recommendation_notes(report) if n.text.startswith("Rupees")]


def test_with_no_fleet_that_meets_the_slo_the_closest_to_both_limits_is_shown():
    """The per-token limit binds: the first-token time is the same on every fleet, and the
    lowest of it was the smallest fleet, the one farthest from the limit that binds."""
    from kv_routing_sim.eval.pareto import Point
    from kv_routing_sim.eval.recommend import recommend

    def point(n, tpot):
        return Point(policy="session-sticky", n_replicas=n, hit_rate=0.9, p95_ttft_ms=500.0,
                     p50_ttft_ms=300.0, inr_per_1k=float("inf"), throughput_rps=1.0,
                     load_imbalance=1.0, meets_slo=False, calibrated=True, p95_tpot_ms=tpot)

    points = [point(5, 163.4), point(8, 121.0), point(12, 102.9)]
    old = recommend(points)
    assert old.chosen.n_replicas == 5 and "showing the lowest-p95 option" in old.reason
    new = recommend(points, by_fleet=True, limits_ms=(2000.0, 100.0))
    assert new.chosen.n_replicas == 12
    assert "NO configuration met" in new.reason and "showing the one closest to it" in new.reason
    # Without a per-token limit the first-token time decides, then the smaller fleet.
    assert recommend(points, by_fleet=True, limits_ms=(400.0, None)).chosen.n_replicas == 5


def test_the_slo_line_says_that_a_row_is_a_mean_over_the_seeds(trace):
    report = replay(trace, _options(**{**FAST, "seeds": 3}))
    assert report.slo.endswith("Each row is the mean over the 3 seeds, and it meets the SLO only "
                               "when every seed does.")
    assert "seeds" not in replay(trace, _options(**FAST)).slo


def test_a_target_that_is_long_against_the_log_is_said(tmp_path, trace):
    """A fleet that serves fewer requests than arrive builds a queue. On a log of a minute the
    queue stays under a target of five minutes, and one replica that served half the load was
    recommended as "not at the edge"."""
    rows = [_row(i) for i in range(12)]                        # eleven seconds
    report = replay(_log(tmp_path, rows), _options(**FAST))
    (note,) = _notes(report, "Latency target")
    assert note.warning and note.text.startswith(
        "Latency target: the first-token target (2.0 s) is long against the log (11 s).")
    assert not _notes(replay(trace, _options(**FAST)), "Latency target")   # a log of minutes
    assert _notes(replay(trace, _options(ttft_slo_ms=300_000, **FAST)), "Latency target")


def _chat_row(i, text, count, **extra):
    return {"id": f"q{i}", "timestamp": i * 30.0, "session_id": f"s{i}",
            "usage": {"prompt_tokens": count, "completion_tokens": 8},
            "messages": [{"role": "user", "content": text}], **extra}


def test_a_text_log_with_two_kinds_of_text_says_how_far_single_prompts_are_off(tmp_path):
    def stand_ins(text):
        report = replay(_log(tmp_path, [_chat_row(0, text, 1)], "one.jsonl"),
                        _options(trace_format="openai-log", **FAST))
        return report.trace["prompt_text"]["stand_in_tokens"]

    words = [" ".join(f"word{(i * 7 + k) % 91}" for k in range(300)) for i in range(20)]
    dense = [" ".join(f"{(i * 13 + k) % 97:04x}" for k in range(300)) for i in range(10)]
    rows = [_chat_row(i, t, stand_ins(t)) for i, t in enumerate(words)]
    rows += [_chat_row(100 + i, t, 2 * stand_ins(t)) for i, t in enumerate(dense)]
    report = replay(_log(tmp_path, rows, "mixed.jsonl"),
                    _options(trace_format="openai-log", **FAST))
    said = sum(row["usage"]["prompt_tokens"] for row in rows)
    assert report.trace["traffic"]["prompt_tokens"] == pytest.approx(said, rel=0.005)
    (note,) = _notes(report, "Prompt text")
    assert "The counts of single requests lie between 1.00 and 2.00 times their stand-ins, so " \
        "the log holds kinds of text that a tokenizer cuts differently." in note.text
    assert "One factor fits them in total only" in note.text
    assert "the load simulated is" not in note.text      # the total is the log's own


def test_text_in_a_script_without_spaces_is_said(tmp_path):
    """Chinese text without token counts was read at four characters a token, a third of what
    it is, and the report spoke only of block boundaries."""
    text = "这是一个用于测试的提示语句子内容" * 40
    bare = [{k: v for k, v in _chat_row(i, text, 1).items() if k != "usage"} | {"max_tokens": 8}
            for i in range(6)]
    report = replay(_log(tmp_path, bare, "zh.jsonl"), _options(trace_format="openai-log", **FAST))
    note = _notes(report, "Prompt text")[0].text
    assert "of the text's characters are outside ASCII" in note
    assert "the prompts without a token count are too short here" in note
    # With the engine's counts the factor corrects it, and a tokenizer does explain the ratio.
    counted = [_chat_row(i, text, 600) for i in range(6)]
    report = replay(_log(tmp_path, counted, "zh2.jsonl"),
                    _options(trace_format="openai-log", **FAST))
    note = _notes(report, "Prompt text")[0].text
    assert "is unusual for text" not in note
    assert "Text in a script without spaces, such as Chinese" in note
    assert "are too short here" not in note


def test_several_models_a_user_field_and_follow_ups_are_said(tmp_path):
    rows = [_row(i, model="adapter-a" if i % 2 else "adapter-b") for i in range(12)]
    report = replay(_log(tmp_path, rows, "models.jsonl"), _options(**FAST))
    (note,) = _notes(report, "Models")
    assert note.warning and note.text.startswith("Models: the log names 2 models.")
    assert report.trace["assumed"]["models_kept_apart"] == 2
    assert not _notes(replay(_log(tmp_path, [_row(i, model="one") for i in range(12)],
                                  "one.jsonl"), _options(**FAST)), "Models")
    # A user is not a conversation, and the report says which field the session came from.
    users = [_row(i, session=None, user_id=f"u{i % 3}") for i in range(12)]
    report = replay(_log(tmp_path, users, "users.jsonl"), _options(**FAST))
    assert any("the session id was read from `user_id`" in n.text
               for n in _notes(report, "Sessions"))
    # The cache model holds answers but cannot match them later: said where a session has a
    # follow-up.
    assert _notes(report, "Answers") and not _notes(report, "Answers")[0].warning
    alone = [_row(i, session=f"s{i}") for i in range(12)]
    assert not _notes(replay(_log(tmp_path, alone, "alone.jsonl"), _options(**FAST)), "Answers")


def test_a_profile_is_named_and_what_calibrate_assumed_is_repeated(tmp_path, trace):
    from kv_routing_sim import data
    from kv_routing_sim.report import render_markdown

    report = replay(trace, _options(**FAST))
    assert ("Profile: `t4-qwen3-4b-vllm0.30.0-ctx` (Tesla T4, Qwen/Qwen3-4B, vLLM 0.30.0), "
            "calibrated.") in render_markdown(report.as_dict())
    assert not _notes(report, "Profile")
    raw = json.loads(data.profiles()[PROFILE].read_text(encoding="utf-8"))
    raw["_source"] = {**(raw.get("_source") or {}), "engine": {"assumed": ["max_num_seqs"]}}
    mine = tmp_path / "mine.json"
    mine.write_text(json.dumps(raw))
    report = replay(trace, _options(profile=str(mine), **FAST))
    (note,) = _notes(report, "Profile")
    assert note.warning and "its limit on requests in one batch (256) was not read from the " \
        "engine" in note.text
    # A profile in which decode takes no time sized every fleet at one replica, without a word.
    for names in (("prefill_base_s", "prefill_per_token_s", "prefill_attn_s"),
                  ("decode_base_s", "decode_per_seq_s", "decode_per_ctx_token_s")):
        mine.write_text(json.dumps({**raw, **dict.fromkeys(names, 0.0)}))
        with pytest.raises(ConfigError, match="are all 0, so .* would take no time"):
            replay(trace, _options(profile=str(mine), **FAST))


def test_a_profile_marked_calibrated_above_its_own_limit_is_refused(tmp_path, trace):
    from kv_routing_sim import data

    raw = json.loads(data.profiles()[PROFILE].read_text(encoding="utf-8"))
    raw["_source"] = {**(raw.get("_source") or {}), "max_error": 0.05}
    mine = tmp_path / "mine.json"
    mine.write_text(json.dumps({**raw, "calibration_error": 0.9}))
    with pytest.raises(ConfigError, match="calibrated is true, and its calibration_error of 0.9 "
                                          "is above the 0.05 it was checked against"):
        replay(trace, _options(profile=str(mine), **FAST))
    mine.write_text(json.dumps({**raw, "calibration_error": 0.01}))
    assert replay(trace, _options(profile=str(mine), **FAST)).calibrated



# What the third review found in the reading of a log.


def _base_rows(n_sessions=40, turns=4):
    """Sessions of `turns` requests, each turn re-sending the conversation so far."""
    rows = []
    for s in range(n_sessions):
        history = list(range(10_000 + 997 * s, 10_000 + 997 * s + 200))
        for t in range(turns):
            history = history + list(range(50_000 + 1_000 * s + 37 * t,
                                           50_000 + 1_000 * s + 37 * t + 60))
            rows.append({"request_id": f"s{s}t{t}", "timestamp": 1_700_000_000.25 + 3 * s + 7 * t,
                         "prompt_token_ids": history, "num_generated_tokens": 16,
                         "session_id": f"s{s}"})
    return rows


def test_a_user_id_never_fills_in_for_a_missing_session_id(tmp_path):
    """With `session_id: null` on some lines and `user_id` on all, those lines were grouped by
    user, mixed with the real sessions, and nothing was said."""
    rows = _base_rows()
    for row in rows[:16]:
        row["session_id"] = None
    plain = replay(_log(tmp_path, rows, "plain.jsonl"), _options(**FAST))
    with_users = [{**row, "user_id": f"u{i % 5}"} for i, row in enumerate(rows)]
    report = replay(_log(tmp_path, with_users, "users.jsonl"), _options(**FAST))
    assert report.trace["traffic"] == plain.trace["traffic"]
    assert report.points == plain.points
    assert "16 of 160 requests have no session id" in _notes(report, "Sessions")[0].text
    assert report.trace["fields_read"]["the session"] == ["session_id"]
    # A log with users and no session at all is read by user, and the report says so.
    only_users = [{k: v for k, v in row.items() if k != "session_id"} for row in with_users]
    report = replay(_log(tmp_path, only_users, "only.jsonl"), _options(**FAST))
    assert any("the session id was read from `user_id`" in n.text
               for n in _notes(report, "Sessions"))
    # The chat format the same way, with `user`.
    chats = [{"id": row["request_id"], "created": row["timestamp"], "prompt": "x " * 50,
              "usage": {"completion_tokens": 8}, "user": f"u{i % 5}",
              **({"session_id": row["session_id"]} if row["session_id"] else {})}
             for i, row in enumerate(rows)]
    report = replay(_log(tmp_path, chats, "chats.jsonl"), _options(trace_format="openai-log",
                                                                   **FAST))
    assert "16 of 160 requests have no session id" in _notes(report, "Sessions")[0].text


def test_placeholders_are_no_session_and_one_huge_session_is_said(tmp_path):
    rows = _base_rows()
    for row in rows[:8]:
        row["session_id"] = None
    missing = replay(_log(tmp_path, rows, "null.jsonl"), _options(**FAST))
    for word in ("None", "null", " NaN ", "n/a", "-", "undefined"):
        for row in rows[:8]:
            row["session_id"] = word
        report = replay(_log(tmp_path, rows, "word.jsonl"), _options(**FAST))
        assert report.trace["traffic"] == missing.trace["traffic"], word
    # A word the reader cannot know: one session with 96 of 160 requests is said.
    for row in rows[:96]:
        row["session_id"] = "anonymous"
    report = replay(_log(tmp_path, rows, "anon.jsonl"), _options(**FAST))
    (note,) = [n for n in _notes(report, "Sessions") if "`anonymous`" in n.text]
    assert note.warning and note.text.startswith(
        "Sessions: the session id `anonymous` has 96 of the 160 requests, where a typical "
        "session has 4.")
    # Ordinary sessions of a few lengths are not.
    assert not [n for n in _notes(replay(_log(tmp_path, _base_rows(), "ok.jsonl"),
                                         _options(**FAST)), "Sessions")]


def test_the_same_request_some_milliseconds_apart_is_a_repeat(tmp_path):
    """Two log sinks write each request 3 ms apart. Nothing was said, and the fleet was sized
    for twice the load."""
    rows = [{k: v for k, v in row.items() if k != "request_id"} for row in _base_rows(10)]
    twice = rows + [{**row, "timestamp": row["timestamp"] + 0.003} for row in rows]
    report = replay(_log(tmp_path, twice, "twice.jsonl"), _options(**FAST))
    assert report.trace["traffic"]["same_as_an_earlier_request"] == 40
    assert "40 requests are the same as an earlier one" in _notes(report, "Repeated")[0].text
    # The same prompt sent again minutes later is a new request.
    later = rows + [{**row, "timestamp": row["timestamp"] + 600} for row in rows]
    report = replay(_log(tmp_path, later, "later.jsonl"), _options(**FAST))
    assert report.trace["traffic"]["same_as_an_earlier_request"] == 0


def test_a_text_log_of_many_short_chats_and_few_long_prompts_keeps_its_total(tmp_path):
    """The factor was the median over requests: a hundred chats of one word, whose count is
    mostly the chat template, set it for the long prompts, and the log was read at five times
    its tokens, with a note that said both "add up" and "299% too high"."""
    long_text = " ".join(f"word{k % 7}" for k in range(1500))
    def stand_ins(text):
        one = replay(_log(tmp_path, [_chat_row(0, text, 1)], "one.jsonl"),
                     _options(trace_format="openai-log", **FAST))
        return one.trace["prompt_text"]["stand_in_tokens"]

    rows = [_chat_row(i, "hello", 5) for i in range(100)]
    rows += [_chat_row(200 + i, long_text, stand_ins(long_text)) for i in range(40)]
    report = replay(_log(tmp_path, rows, "mix.jsonl"), _options(trace_format="openai-log",
                                                                  **FAST))
    said = sum(row["usage"]["prompt_tokens"] for row in rows)
    assert report.trace["traffic"]["prompt_tokens"] == pytest.approx(said, rel=0.05)
    note = _notes(report, "Prompt text")[0].text
    assert "too high" not in note and "too low" not in note


def test_answers_of_zero_tokens_and_long_answers_are_said(tmp_path):
    rows = _base_rows(10)
    for row in rows[::3]:
        row["num_generated_tokens"] = 0
    report = replay(_log(tmp_path, rows, "zero.jsonl"), _options(**FAST))
    (note,) = _notes(report, "Answer lengths")
    assert note.warning and note.text.startswith("Answer lengths: 14 of 40 requests have an "
                                                 "answer of 0 tokens in the log.")
    # Short prompts with answers of 6,000 tokens are timed beyond the measured range.
    rows = [{**row, "prompt_token_ids": row["prompt_token_ids"][:300],
             "num_generated_tokens": 6000} for row in _base_rows(3, 1)]
    report = replay(_log(tmp_path, rows, "long.jsonl"), _options(**FAST))
    (note,) = _notes(report, "Outside the measured range")
    assert note.text.startswith("Outside the measured range: with their answers, 3 of 3 "
                                "requests (100%) reach a context longer than 1,984 tokens")


def test_small_notes_of_the_third_review(tmp_path):
    # Times that all end in .5 are not whole seconds, though they are counted from the first.
    rows = [{**row, "timestamp": 1_700_000_000.5 + (i // 4)}
            for i, row in enumerate(_base_rows(10))]
    report = replay(_log(tmp_path, rows, "half.jsonl"), _options(**FAST))
    assert report.trace["traffic"]["times_in_whole_seconds"] is False
    assert "whole seconds" not in _notes(report, "Arrival times")[0].text
    # An empty list of ids beside text: the text is the prompt, and the report says so.
    rows = [{"timestamp": i, "prompt_token_ids": [], "prompt": "some words " * 30,
             "num_generated_tokens": 8, "session_id": f"s{i}"} for i in range(6)]
    report = replay(_log(tmp_path, rows, "empty.jsonl"), _options(**FAST))
    assert report.trace["fields_read"]["the prompt"] == ["prompt"]
    # A line that is not a request may be skipped: the note does not say it was one.
    lines = [json.dumps(row) for row in _base_rows(3)] + ['{"header": "vllm log v1"}']
    path = tmp_path / "header.jsonl"
    path.write_text("\n".join(lines) + "\n")
    (note,) = _notes(replay(path, _options(**FAST)), "Skipped records")
    assert "If those records were requests, the log's real load is higher" in note.text


def test_replica_counts_that_were_not_run_below_the_pick_are_said():
    """`--replicas 1,2,4,8` called 8 "the fewest replicas meeting the SLO" where 6 met it."""
    def report(counts, chosen):
        points = [{"policy": "round-robin", "n_replicas": n, "meets_slo": n >= chosen,
                   "inr_per_1k_requests": 10.0 if n >= chosen else None} for n in counts]
        pick = next(p for p in points if p["n_replicas"] == chosen)
        return {"recommendation": {"recommended": pick, "tied_with": []}, "points": points,
                "targets": {"gpus_per_instance": 1}}

    def gaps(counts, chosen):
        return [n.text for n in recommendation_notes(report(counts, chosen))
                if n.text.startswith("Replica counts")]

    assert gaps([1, 2, 4, 8], 4) == [("Replica counts: 3 was not run, so a fleet smaller than 4 "
                                      "may meet the SLO too. Run --replicas 3-4 to know.")]
    assert gaps([3, 4, 5], 3) == [("Replica counts: 1 to 2 were not run, so a fleet smaller "
                                   "than 3 may meet the SLO too. Run --replicas 1-3 to know.")]
    assert gaps([1, 2, 3, 4], 3) == [] and gaps([1, 2], 1) == []
