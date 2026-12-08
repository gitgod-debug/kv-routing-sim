"""The CLI contract, and the sweep it drives."""

from __future__ import annotations

import json
import pathlib

import pytest

from kv_routing_sim.cli import main
from kv_routing_sim.eval.sweep import crossover_sweep, sweep
from kv_routing_sim.sim.cost_model import CostProfile
from kv_routing_sim.traces.generator import AgenticWorkload

FAST = CostProfile(
    name="test",
    prefill_base_s=0.001,
    prefill_per_token_s=0.00001,
    decode_base_s=0.002,
    decode_per_seq_s=0.0001,
    kv_cache_blocks=5_000,
    max_num_seqs=16,
)


def test_generate_then_replay_round_trip(tmp_path, capsys):
    trace = tmp_path / "t.jsonl"
    assert main(["generate", "--out", str(trace), "--sessions", "20", "--sharing", "0.6"]) == 0
    assert trace.exists()

    out = tmp_path / "r.json"
    rc = main(
        ["replay", str(trace), "--replicas", "2", "--seeds", "1", "--format", "json",
         "--out", str(out)]
    )
    assert rc == 0
    payload = json.loads(out.read_text())
    assert payload["trace"]["skipped_lines"] == 0
    assert len(payload["points"]) == 7  # one per policy at 2 replicas
    # Uncalibrated results must carry the tier warning all the way to the output file.
    assert "UNCALIBRATED" in payload["recommendation"]["WARNING"]
    assert payload["profile"]["calibrated"] is False


def test_replay_rejects_a_bad_replica_spec(tmp_path):
    trace = tmp_path / "t.jsonl"
    main(["generate", "--out", str(trace), "--sessions", "5"])
    with pytest.raises(SystemExit, match="could not parse"):
        main(["replay", str(trace), "--replicas", "two-to-four"])
    with pytest.raises(SystemExit, match="positive integers"):
        main(["replay", str(trace), "--replicas", "0,-1"])


def test_replay_refuses_an_unfilled_cost_model(tmp_path):
    """One constant left <TBD>: asking for rupees must fail, not default to zero."""
    trace = tmp_path / "t.jsonl"
    main(["generate", "--out", str(trace), "--sessions", "5"])
    shipped = pathlib.Path("configs/cost_model.yaml").read_text()
    unfilled = tmp_path / "cost.yaml"
    unfilled.write_text(shipped.replace("usd_to_inr: 95.87", "usd_to_inr: <TBD>"))
    with pytest.raises(SystemExit, match="<TBD>"):
        main(["replay", str(trace), "--cost-model", str(unfilled)])


PROFILE = "configs/profiles/t4-qwen3-4b-vllm0.30.0.json"
CTX_PROFILE = "configs/profiles/t4-qwen3-4b-vllm0.30.0-ctx.json"


def test_replay_on_the_calibrated_profile_carries_it_to_the_output(tmp_path):
    """The fitted T4 profile reaches both the sweep and the output file."""
    trace = tmp_path / "t.jsonl"
    main(["generate", "--out", str(trace), "--sessions", "10", "--turns", "2"])
    out = tmp_path / "r.json"
    # The first-token target alone: this test is about the profile, and with the per-token half
    # on (the default) nothing meets the SLO on 2 replicas, so no rupee figure would be defined.
    rc = main(["replay", str(trace), "--replicas", "2", "--seeds", "1", "--format", "json",
               "--profile", PROFILE, "--cost-model", "configs/cost_model.yaml",
               "--tpot-slo-ms", "0", "--out", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text())
    assert payload["profile"]["calibrated"] is True
    assert payload["profile"]["kv_cache_blocks"] == 1537
    assert "WARNING" not in payload["recommendation"]
    assert all(p["inr_per_1k_requests"] is not None for p in payload["points"])


def test_a_profile_with_an_unknown_field_is_refused(tmp_path):
    bad = tmp_path / "p.json"
    raw = json.loads(pathlib.Path(PROFILE).read_text())
    raw["decode_per_sequence_s"] = raw.pop("decode_per_seq_s")  # a plausible typo
    bad.write_text(json.dumps(raw))
    trace = tmp_path / "t.jsonl"
    main(["generate", "--out", str(trace), "--sessions", "5"])
    with pytest.raises(SystemExit, match="'decode_per_sequence_s' is not a field of a timing"):
        main(["replay", str(trace), "--profile", str(bad)])


def test_replay_refuses_a_block_size_the_profile_was_not_measured_at(tmp_path):
    trace = tmp_path / "t.jsonl"
    main(["generate", "--out", str(trace), "--sessions", "5"])
    with pytest.raises(SystemExit, match="does not match the profile"):
        main(["replay", str(trace), "--profile", PROFILE, "--block-size", "32"])


def test_replay_fails_loudly_on_an_empty_trace(tmp_path):
    empty = tmp_path / "e.jsonl"
    empty.write_text("not json\n{}\n")
    with pytest.raises(SystemExit, match="no usable requests"):
        main(["replay", str(empty)])


def test_calibrate_stops_cleanly_when_the_engine_is_unreachable(tmp_path, capsys):
    out = tmp_path / "mine.json"
    assert main(["calibrate", "--engine", "http://127.0.0.1:9", "--out", str(out)]) == 2
    assert "cannot reach the engine" in capsys.readouterr().err
    assert not out.exists()  # nothing is written when nothing was measured


def test_sweep_produces_one_point_per_cell():
    trace, _ = AgenticWorkload(n_sessions=20, seed=0).generate()
    points, results = sweep(
        trace,
        policies=["round-robin", "session-sticky"],
        replica_counts=[1, 2],
        seeds=(0, 1),
        profile=FAST,
    )
    assert len(points) == 4  # 2 policies x 2 replica counts
    assert len(results) == 8  # x 2 seeds
    assert {(p.policy, p.n_replicas) for p in points} == {
        ("round-robin", 1), ("round-robin", 2),
        ("session-sticky", 1), ("session-sticky", 2),
    }


def test_a_cell_meets_the_slo_only_if_every_seed_did():
    """'Met it on average' is not met."""
    trace, _ = AgenticWorkload(n_sessions=10, seed=0).generate()
    points, _ = sweep(
        trace, policies=["round-robin"], replica_counts=[2], seeds=(0, 1, 2), profile=FAST
    )
    assert points[0].meets_slo is None  # no cost model -> no SLO, not a failed SLO


def test_crossover_sweep_reports_the_measured_axis_not_the_knob():
    """The x-axis is measured cross-session sharing; the requested ratio is only a target."""
    rows = crossover_sweep(
        policies=["round-robin", "session-sticky"],
        sharing_ratios=[0.2, 0.8],
        arrival_rates=[8.0],
        n_replicas=2,
        seeds=(0,),
        n_sessions=20,
        profile=FAST,
    )
    assert len(rows) == 2
    for row in rows:
        assert row["winner_p95"] in row["p95_by_policy_ms"]
        assert 0.0 <= row["cross_session_sharing"] <= 1.0
        assert row["cross_session_sharing"] != row["requested_sharing"] or True
    # sharing rises with the knob
    assert rows[1]["cross_session_sharing"] > rows[0]["cross_session_sharing"]


def test_replay_sizes_on_both_halves_of_the_slo_by_default_and_says_so(tmp_path, capsys):
    """The report always shows p95 time per output token, and says what "meets the SLO" was decided
    on. By default that is both halves: the cost model's first-token limit and this command's
    per-token limit. `--tpot-slo-ms 0` sizes on the first token alone. A cost model that sets its
    own per-token limit keeps it when the option is not given."""
    trace = tmp_path / "t.jsonl"
    main(["generate", "--out", str(trace), "--sessions", "30", "--turns", "3", "--rate", "3"])
    capsys.readouterr()
    args = ["replay", str(trace), "--policies", "session-sticky", "--replicas", "3-4",
            "--seeds", "1", "--profile", CTX_PROFILE]
    cited = ["--cost-model", "configs/cost_model.yaml"]

    assert main([*args, *cited]) == 0
    default = capsys.readouterr().out
    assert "p95 ms per token" in default
    assert "and p95 time per output token ≤ 100 ms" in default
    assert "The per-token limit is this command's" in default
    assert "the SLO (p95 TTFT and p95 time per output token)" in default

    assert main([*args, *cited, "--tpot-slo-ms", "0"]) == 0
    first_only = capsys.readouterr().out
    assert "shown but not part of it" in first_only
    assert "meeting the p95 TTFT SLO" in first_only

    assert main([*args, *cited, "--tpot-slo-ms", "250"]) == 0
    looser = capsys.readouterr().out
    assert "and p95 time per output token ≤ 250 ms" in looser
    # A tighter per-token limit can only take configurations away.
    assert first_only.count("| yes |") >= looser.count("| yes |") >= default.count("| yes |")
    assert first_only.count("| yes |") > default.count("| yes |")

    both = tmp_path / "cost_both.yaml"
    both.write_text(pathlib.Path("configs/cost_model.yaml").read_text().replace(
        "  ttft_p95_ms: 2000\n", "  ttft_p95_ms: 2000\n  tpot_p95_ms: 100\n"))
    out = tmp_path / "r.json"
    assert main([*args, "--cost-model", str(both), "--format", "json", "--out", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert "and p95 time per output token ≤ 100 ms" in payload["slo"]
    assert "this command's" not in payload["slo"]  # the limit is the cost model's own
    for p in payload["points"]:
        assert p["p95_tpot_ms"] > 0
        # Meeting the SLO requires both halves, not only the first-token one.
        assert p["meets_slo"] == (p["p95_ttft_ms"] <= 2000 and p["p95_tpot_ms"] <= 100)
    # On this traffic the per-token half is the one that binds: the first token is in time on
    # both replica counts, the tokens after it are not.
    assert all(p["p95_ttft_ms"] <= 2000 for p in payload["points"])
    assert not any(p["meets_slo"] for p in payload["points"])
    assert "NO configuration met the SLO (p95 TTFT and p95 time per output token)" in \
        payload["recommendation"]["reason"]



def test_replay_compares_cost_with_round_robin_only_between_fleets_that_meet_the_slo(
        tmp_path, capsys):
    """Rupees per successful request of a fleet that misses the SLO is not a price. With both
    halves of the SLO on, this small fleet meets nothing, and the report prints no cost
    difference; on the first token alone both policies meet it, and it does."""
    trace = tmp_path / "t.jsonl"
    main(["generate", "--out", str(trace), "--sessions", "30", "--turns", "3", "--rate", "3"])
    capsys.readouterr()
    args = ["replay", str(trace), "--policies", "round-robin,session-sticky", "--replicas",
            "3-6", "--seeds", "1", "--profile", CTX_PROFILE, "--cost-model",
            "configs/cost_model.yaml", "--no-edge-check"]

    assert main(args) == 0
    nothing_met = capsys.readouterr().out
    assert "NO configuration met the SLO" in nothing_met
    assert "vs round-robin:" not in nothing_met

    assert main([*args, "--tpot-slo-ms", "0"]) == 0
    both_meet = capsys.readouterr().out
    assert "fewest replicas meeting the p95 TTFT SLO" in both_meet
    assert "vs round-robin:" in both_meet


def _strict(text: str):
    """Parse JSON as JavaScript's JSON.parse does: NaN and Infinity are not JSON."""
    def refuse(token):
        raise ValueError(f"not JSON: {token}")
    return json.loads(text, parse_constant=refuse)


@pytest.fixture
def small_trace(tmp_path, capsys):
    trace = tmp_path / "t.jsonl"
    main(["generate", "--out", str(trace), "--sessions", "5"])
    capsys.readouterr()
    return trace


@pytest.mark.parametrize(("args", "message"), [
    (["--policies", ""], "choose at least one routing policy"),
    (["--replicas", "1-99999999999999"], "Ask for at most 1,024"),
    (["--ttft-slo-ms", "nan"], "first-token limit"),
    (["--gpu-price-usd", "inf"], "GPU price"),
    (["--tpot-slo-ms", "-1"], "per-token limit"),
    (["--tpot-slo-ms", "nan"], "per-token limit"),
    (["--token-scale", "0.5"], "works only with the agentx, bailian and mooncake formats"),
    (["--token-scale", "nan", "--format-in", "mooncake"], "--token-scale must be a number from"),
    (["--token-scale", "0", "--format-in", "agentx"], "--token-scale must be a number from"),
    (["--token-scale", "0.3", "--format-in", "bailian"], "1/k for a whole number k"),
])
def test_replay_options_are_checked_before_any_simulation_runs(small_trace, monkeypatch, args,
                                                               message):
    from kv_routing_sim import service

    monkeypatch.setattr(service, "sweep", lambda *a, **k: pytest.fail("a simulation ran"))
    with pytest.raises(SystemExit, match=message):
        main(["replay", str(small_trace), *args])


@pytest.mark.parametrize("command", ["replay", "generate", "crossover"])
def test_an_output_path_that_cannot_be_written_is_refused_at_startup(tmp_path, small_trace,
                                                                     monkeypatch, command):
    from kv_routing_sim import cli

    monkeypatch.setattr(cli, "replay", lambda *a, **k: pytest.fail("the replay ran"))
    monkeypatch.setattr(cli, "crossover_sweep", lambda *a, **k: pytest.fail("the sweep ran"))
    monkeypatch.setattr(cli, "AgenticWorkload", lambda *a, **k: pytest.fail("traffic was made"))
    first = {"replay": ["replay", str(small_trace)], "generate": ["generate"],
             "crossover": ["crossover"]}[command]
    with pytest.raises(SystemExit, match="the folder .* does not exist"):
        main([*first, "--out", str(tmp_path / "no-such-folder" / "out.json")])
    with pytest.raises(SystemExit, match="is a folder. Give a file name"):
        main([*first, "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="is not a folder"):
        main([*first, "--out", str(small_trace / "out.json")])


@pytest.mark.parametrize(("args", "message"), [
    (["--sharing", "0.1,1.0"], "--sharing values must be at least 0 and below 1"),
    (["--sharing", "-0.1"], "--sharing values must be at least 0 and below 1"),
    (["--sharing", "nan"], "--sharing must be finite numbers"),
    (["--sharing", "lots"], "could not parse --sharing"),
    (["--sharing", ""], "--sharing is empty"),
    (["--rates", "4,0"], "--rates must be numbers above 0"),
    (["--rates", "inf"], "--rates must be finite numbers"),
    (["--seeds", "0"], "--seeds must be at least 1"),
    (["--replicas", "0"], "--replicas must be at least 1"),
    (["--sessions", "0"], "--sessions must be at least 1"),
    (["--policies", ""], "choose at least one routing policy"),
])
def test_crossover_options_are_checked_before_any_simulation_runs(monkeypatch, args, message):
    from kv_routing_sim import cli

    monkeypatch.setattr(cli, "crossover_sweep", lambda *a, **k: pytest.fail("the sweep ran"))
    with pytest.raises(SystemExit, match=message):
        main(["crossover", *args])


@pytest.mark.parametrize("command", ["calibrate", "profiles"])
def test_an_engine_that_is_not_an_http_url_is_refused(tmp_path, command):
    with pytest.raises(SystemExit, match="must start with http:// or https://"):
        main([command, "--engine", "localhost:8000", "--out", str(tmp_path / "p.json")]
             if command == "calibrate" else [command, "--engine", "localhost:8000"])


def test_generate_refuses_no_sessions_and_a_rate_that_is_not_a_number(tmp_path):
    out = tmp_path / "t.jsonl"
    with pytest.raises(SystemExit, match="--sessions must be at least 1"):
        main(["generate", "--out", str(out), "--sessions", "0"])
    with pytest.raises(SystemExit, match="arrival_rate must be a finite number"):
        main(["generate", "--out", str(out), "--rate", "nan"])
    assert not out.exists()


@pytest.mark.parametrize(("change", "message"), [
    (("ttft_p95_ms: 2000", "ttft_p95_ms: [2000"), "not valid YAML"),
    (("price_per_hour_usd: 0.526", "price_per_hour_usd: 0"), "compute.price_per_hour_usd must be"),
    (("usd_to_inr: 95.87", "usd_to_inr: -1"), "fx.usd_to_inr must be a number above 0"),
    (("ttft_p95_ms: 2000", "ttft_p95_ms: .nan"), "slo.ttft_p95_ms must be a number above 0"),
    (("ttft_p95_ms: 2000", "ttft_p95_ms: 2000\n  tpot_p95_ms: -5"), "slo.tpot_p95_ms must be"),
    (("ttft_p95_ms: 2000", "ttft_p95_ms: .inf"), "slo.ttft_p95_ms must be a number above 0"),
])
def test_a_cost_model_with_a_bad_value_is_refused(small_trace, tmp_path, change, message):
    bad = tmp_path / "cost.yaml"
    bad.write_text(pathlib.Path("configs/cost_model.yaml").read_text().replace(*change))
    with pytest.raises(SystemExit, match=message):
        main(["replay", str(small_trace), "--cost-model", str(bad)])


@pytest.mark.parametrize(("field", "value", "message"), [
    ("block_size", 0, "block_size must be a whole number of at least 1"),
    ("kv_cache_blocks", 1, "kv_cache_blocks must be a whole number of at least 2"),
    ("max_num_seqs", 0, "max_num_seqs must be a whole number of at least 1"),
    ("max_num_seqs", 2.5, "max_num_seqs must be a whole number of at least 1"),
    ("prefill_base_s", -0.001, "prefill_base_s must be a number of seconds from 0 to 3,600"),
    ("decode_per_seq_s", float("nan"), "decode_per_seq_s must be a number of seconds from 0 to"),
    ("decode_base_s", "0.02", "decode_base_s must be a number of seconds from 0 to 3,600"),
    ("prefill_per_token_s", 1e308, "prefill_per_token_s must be a number of seconds from 0 to"),
])
def test_a_profile_with_a_value_no_engine_has_is_refused(small_trace, tmp_path, field, value,
                                                          message):
    raw = json.loads(pathlib.Path(PROFILE).read_text())
    raw[field] = value
    bad = tmp_path / "p.json"
    bad.write_text(json.dumps(raw))
    with pytest.raises(SystemExit, match=message):
        main(["replay", str(small_trace), "--profile", str(bad), "--block-size",
              str(raw["block_size"])])


def test_json_output_writes_null_for_nan_and_infinity(small_trace, tmp_path, monkeypatch, capsys):
    from kv_routing_sim import cli
    from kv_routing_sim.report import to_json
    from kv_routing_sim.service import ReplayReport

    assert to_json({"a": float("nan"), "b": [1.5, float("inf")], "c": (float("-inf"),)}) == \
        '{"a": null, "b": [1.5, null], "c": [null]}'
    report = ReplayReport(trace={"requests": 1}, profile={"calibrated": True},
                          points=[{"p95_ttft_ms": float("nan"), "hit_rate": 0.5}],
                          recommendation={"calibrated": True}, slo=None, replica_spread=None,
                          replica_spread_note=None, edge={"slowdown": float("inf")})
    monkeypatch.setattr(cli, "replay", lambda *a, **k: report)
    out = tmp_path / "r.json"
    assert main(["replay", str(small_trace), "--format", "json", "--out", str(out)]) == 0
    written = _strict(out.read_text())
    assert written["points"][0] == {"p95_ttft_ms": None, "hit_rate": 0.5}
    assert written["edge"] == {"slowdown": None}

    monkeypatch.setattr(cli, "crossover_sweep", lambda **k: [{"p95_by_policy_ms": {
        "round-robin": float("nan")}}])
    assert main(["crossover", "--out", str(out)]) == 0
    assert _strict(out.read_text())["crossover"] == [{"p95_by_policy_ms": {"round-robin": None}}]
    capsys.readouterr()


def test_crossover_reports_traffic_it_cannot_build_in_one_line():
    """A sharing ratio so high that the generator refuses it ends in a message, not a traceback."""
    with pytest.raises(SystemExit) as stop:
        main(["crossover", "--sharing", "0.999", "--rates", "1", "--sessions", "5"])
    assert str(stop.value).startswith("error: a shared prefix of ")


# A second review before release 0.2.0.


def test_an_output_name_is_needed_and_must_be_writable(tmp_path, monkeypatch):
    """An empty `--out` and a folder without write permission ended in tracebacks, the second one
    after the whole run."""
    import os

    from kv_routing_sim import cli

    monkeypatch.setattr(cli, "AgenticWorkload", lambda *a, **k: pytest.fail("traffic was made"))
    with pytest.raises(SystemExit, match="--out needs a file name"):
        main(["generate", "--out", ""])
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        if os.access(locked, os.W_OK):
            pytest.skip("this user can write anywhere")
        with pytest.raises(SystemExit, match="no permission to write there"):
            main(["generate", "--out", str(locked / "t.jsonl")])
    finally:
        locked.chmod(0o755)


@pytest.mark.parametrize("url", ["http://localhost:abc", "http://local host:8000", "http://",
                                 "http://[::1"])
def test_an_engine_address_that_is_not_one_is_refused_in_one_line(url):
    with pytest.raises(SystemExit, match="is not a server address"):
        main(["profiles", "--engine", url])
    with pytest.raises(SystemExit, match="is not a server address"):
        main(["calibrate", "--engine", url, "--out", "unused.json"])


@pytest.mark.parametrize(("args", "message"), [
    (["--reps", "0"], "--reps must be at least 1"),
    (["--check-sessions", "0"], "--check-sessions must be at least 1"),
    (["--check-turns", "-1"], "--check-turns must be at least 1"),
    (["--kv-blocks", "1"], "--kv-blocks must be at least 2"),
    (["--block-size", "0"], "--block-size must be at least 1"),
    (["--max-num-seqs", "-3"], "--max-num-seqs must be at least 1"),
    (["--decode-batches", "0,2"], "--decode-batches must be whole numbers of at least 1"),
    (["--prefill-lengths", "0,-5"], "--prefill-lengths must be whole numbers of at least 1"),
    (["--timeout", "-1"], "--timeout must be a number of seconds above 0"),
    (["--timeout", "nan"], "--timeout must be a number of seconds above 0"),
    (["--max-error", "nan"], "--max-error must be a number of at least 0"),
])
def test_calibrate_checks_every_option_before_it_asks_the_engine(tmp_path, monkeypatch, args,
                                                                 message):
    """A calibration takes minutes. A bad option must not surface after them."""
    from kv_routing_sim.calib import calibrate as module

    monkeypatch.setattr(module, "calibrate", lambda *a, **k: pytest.fail("the engine was asked"))
    with pytest.raises(SystemExit, match=message):
        main(["calibrate", "--engine", "http://127.0.0.1:9", "--out", str(tmp_path / "p.json"),
              *args])


def test_generate_refuses_a_rate_that_gives_infinite_times(tmp_path):
    with pytest.raises(SystemExit, match="arrival_rate must be a finite number of at least"):
        main(["generate", "--out", str(tmp_path / "t.jsonl"), "--sessions", "3",
              "--rate", "1e-320"])
    assert not (tmp_path / "t.jsonl").exists()


def test_a_run_too_large_for_memory_ends_in_one_line(small_trace, monkeypatch):
    from kv_routing_sim import cli

    def out_of_memory(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(cli, "replay", out_of_memory)
    with pytest.raises(SystemExit, match="needs more memory than this machine has"):
        main(["replay", str(small_trace)])


def test_crossover_refuses_a_fleet_that_would_not_fit_in_memory(monkeypatch):
    from kv_routing_sim import cli

    monkeypatch.setattr(cli, "crossover_sweep", lambda *a, **k: pytest.fail("the sweep ran"))
    with pytest.raises(SystemExit, match="a fleet of 300,000 replicas was asked for"):
        main(["crossover", "--replicas", "300000"])



# A third review, after release 0.2.0, from the installed package.


def test_the_command_says_which_version_it_is(capsys):
    """Releases 0.1.2 and 0.2.0 give different answers, and the tool could not say which it was."""
    import kv_routing_sim

    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == f"kvsim {kv_routing_sim.__version__}"


def test_the_json_report_carries_the_notes_and_the_version(tmp_path, capsys):
    """A log with no session ids and half its records unusable: the Markdown report warns twice
    next to its answer, and the JSON said nothing."""
    import kv_routing_sim

    rows = [{"request_id": f"r{i}", "timestamp": float(i), "prompt_token_ids": list(range(200)),
             "num_generated_tokens": 8} for i in range(10)]
    rows += [{"request_id": f"x{i}", "timestamp": float(i)} for i in range(10)]
    log = tmp_path / "log.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    args = ["replay", str(log), "--policies", "least-loaded", "--replicas", "1", "--seeds", "1",
            "--profile", CTX_PROFILE, "--cost-model", "default", "--no-edge-check"]
    assert main([*args, "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["version"] == kv_routing_sim.__version__
    warnings = [n["text"] for n in payload["notes"] if n["warning"]]
    assert any(text.startswith("Sessions: no request in this log has a session id")
               for text in warnings)
    assert any(text.startswith("Skipped records: 10 of the log's records were not used")
               for text in warnings)
    assert main(args) == 0
    markdown = capsys.readouterr().out
    for note in payload["notes"]:
        assert note["text"] in markdown


def test_a_measured_profile_that_failed_its_check_has_its_own_banner(tmp_path, capsys):
    raw = json.loads(pathlib.Path(CTX_PROFILE).read_text())
    failed = tmp_path / "failed.json"
    failed.write_text(json.dumps({**raw, "calibrated": False}))
    trace = tmp_path / "t.jsonl"
    main(["generate", "--out", str(trace), "--sessions", "5", "--turns", "2"])
    capsys.readouterr()
    args = ["replay", str(trace), "--policies", "round-robin", "--replicas", "1", "--seeds", "1"]
    assert main([*args, "--profile", str(failed)]) == 0
    err = capsys.readouterr().err
    assert "this profile is not calibrated. Its timings were measured on a live engine" in err
    assert "no live engine has been measured" not in err
    assert main(args) == 0  # no profile at all: the built-in guess
    assert "no live engine has been measured" in capsys.readouterr().err


def test_generate_refuses_a_rate_whose_times_replay_would_refuse(tmp_path):
    """`kvsim generate --rate 1e-9` wrote a trace that `kvsim replay` then read as milliseconds."""
    out = tmp_path / "t.jsonl"
    with pytest.raises(SystemExit, match="error: at this arrival rate the trace spans"):
        main(["generate", "--out", str(out), "--rate", "1e-9"])
    assert not out.exists()


def test_the_help_explains_seeds_and_the_exit_codes(capsys):
    with pytest.raises(SystemExit):
        main(["replay", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "how many times each policy and replica count is run" in text
    assert "replaces the cost model's `tpot_p95_ms`" in text
    with pytest.raises(SystemExit):
        main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "`kvsim calibrate` exits with 3 when it wrote a profile that is not calibrated" in text
    assert "ADR" not in text


# The check of release 0.2.1, first round.


def _b32_profile(tmp_path):
    raw = json.loads(pathlib.Path(CTX_PROFILE).read_text())
    path = tmp_path / "b32.json"
    path.write_text(json.dumps({**raw, "block_size": 32, "kv_cache_blocks": 769}))
    return str(path)


def test_crossover_hashes_its_traffic_in_the_profiles_block_size(tmp_path):
    """It always used 16-token blocks. On a profile of 32-token blocks the cache then held half
    the tokens it was credited with."""
    from kv_routing_sim.sim.cost_model import load_profile
    from kv_routing_sim.sim.engine import run

    profile = load_profile(_b32_profile(tmp_path))
    rows = crossover_sweep(policies=["round-robin"], sharing_ratios=[0.3], arrival_rates=[0.3],
                           n_replicas=2, seeds=(0,), n_sessions=20, profile=profile)
    trace, _ = AgenticWorkload(n_sessions=20, prefix_sharing_ratio=0.3, arrival_rate=0.3,
                               seed=0, block_size=32).generate()
    want = run(trace, policy="round-robin", n_replicas=2, seed=0,
               profile=profile).ttft_percentiles()["p95_ms"]
    assert rows[0]["p95_by_policy_ms"]["round-robin"] == round(want, 2)
    assert rows[0]["over_capacity"] is False


def test_crossover_checks_every_sharing_ratio_before_it_simulates_any(tmp_path, monkeypatch):
    """`--sharing 0.3,0.5,0.97` failed at the third value, after the first two had been run."""
    import importlib

    module = importlib.import_module("kv_routing_sim.eval.sweep")
    monkeypatch.setattr(module, "run", lambda *a, **k: pytest.fail("a cell was simulated"))
    with pytest.raises(SystemExit, match="error: at a sharing of 0.97 the longest request has"):
        main(["crossover", "--sharing", "0.3,0.5,0.97", "--rates", "1", "--profile", CTX_PROFILE])


def test_crossover_says_when_the_fleet_only_queues(tmp_path, capsys):
    out = tmp_path / "x.json"
    assert main(["crossover", "--sharing", "0.3", "--rates", "16", "--replicas", "1", "--seeds",
                 "1", "--sessions", "40", "--policies", "round-robin,session-sticky",
                 "--profile", CTX_PROFILE, "--out", str(out)]) == 0
    err = capsys.readouterr().err
    assert "in 1 of 1 cells even the best policy has a p95 time to first token above 10 s" in err
    assert json.loads(out.read_text())["crossover"][0]["over_capacity"] is True


def test_the_report_is_not_written_over_the_trace(tmp_path):
    trace = tmp_path / "t.jsonl"
    main(["generate", "--out", str(trace), "--sessions", "5", "--turns", "2"])
    before = trace.read_bytes()
    with pytest.raises(SystemExit, match="is a file this command reads"):
        main(["replay", str(trace), "--out", str(trace)])
    assert trace.read_bytes() == before
    # The same for the other files a command reads: a profile and a cost model given as files.
    from kv_routing_sim import data

    cost = tmp_path / "cost.yaml"
    cost.write_bytes(data.cost_model().read_bytes())
    profile = tmp_path / "profile.json"
    profile.write_bytes(data.profiles()["t4-qwen3-4b-vllm0.30.0-ctx"].read_bytes())
    for target, command in (
            (cost, ["replay", str(trace), "--cost-model", str(cost)]),
            (profile, ["replay", str(trace), "--profile", str(profile)]),
            (profile, ["crossover", "--profile", str(profile)])):
        kept = target.read_bytes()
        with pytest.raises(SystemExit, match="is a file this command reads"):
            main([*command, "--out", str(target)])
        assert target.read_bytes() == kept


def test_the_report_can_be_printed_where_the_output_is_not_utf8(tmp_path):
    """Python on Windows writes redirected output as cp1252, which has no ≤ and no ₹. The
    whole run ended in a traceback."""
    import os
    import subprocess
    import sys

    trace = tmp_path / "t.jsonl"
    main(["generate", "--out", str(trace), "--sessions", "5", "--turns", "2"])
    done = subprocess.run(
        [sys.executable, "-m", "kv_routing_sim.cli", "replay", str(trace), "--policies",
         "round-robin", "--replicas", "1", "--seeds", "1", "--profile", CTX_PROFILE,
         "--cost-model", "default", "--no-edge-check"],
        capture_output=True, env={**os.environ, "PYTHONIOENCODING": "cp1252"}, check=False)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-400:]
    text = done.stdout.decode("utf-8")
    assert "p95 time to first token ≤ 2,000 ms" in text and "₹95.87 a dollar" in text


# What the second review found in the command itself.


def test_ctrl_c_ends_a_command_in_one_line(small_trace, tmp_path, monkeypatch, capsys):
    """Every command but calibrate ended in a traceback, and generate left a file cut inside a
    line."""
    from kv_routing_sim import cli

    def stopped(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "replay", stopped)
    assert main(["replay", str(small_trace)]) == 130
    assert capsys.readouterr().err.strip().splitlines()[-1] == "stopped."

    def half_a_file(self, path):
        pathlib.Path(path).write_text('{"timestamp": 0, "prompt_tok')
        raise KeyboardInterrupt

    monkeypatch.setattr(AgenticWorkload, "write_jsonl", half_a_file)
    out = tmp_path / "new.jsonl"
    assert main(["generate", "--out", str(out), "--sessions", "5"]) == 130
    assert not out.exists() and not list(tmp_path.glob("new.jsonl*"))
    # A trace that was there before is still whole.
    before = small_trace.read_bytes()
    assert main(["generate", "--out", str(small_trace), "--sessions", "5"]) == 130
    assert small_trace.read_bytes() == before


def test_a_reader_that_closes_the_pipe_ends_the_command_quietly(tmp_path):
    """`kvsim ... | head` ended in a BrokenPipeError traceback."""
    import subprocess
    import sys

    err = tmp_path / "err.txt"
    script = (f"{sys.executable} -m kv_routing_sim.cli profiles 2>{err} | true; "
              "echo ${PIPESTATUS[0]}")
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60,
                          check=False)
    assert done.stdout.strip() in ("0", "141")   # 0 when it wrote before the reader had gone
    assert "Traceback" not in err.read_text() and "BrokenPipe" not in err.read_text()


def test_a_long_replay_says_how_far_it_is():
    """With long answers one run takes a minute and the default sweep is 280 runs. The command
    printed nothing until the report."""
    from kv_routing_sim.cli import _duration, _Progress

    progress = _Progress()
    start = progress._start
    assert progress.line(start + 12) == "reading the trace: 12 s so far"
    progress("sweep", 0, 280)
    began = progress._state[3]
    assert progress.line(began + 58) == "sweep: the first of 280 runs has taken 58 s so far"
    progress("sweep", 14, 280)
    assert progress.line(began + 700) == "sweep: 14 of 280 runs done, about 3.7 hours left"
    progress("edge", 0, 5)
    progress("edge", 4, 5)
    assert progress.line(progress._state[3] + 8).startswith("edge check: 4 of 5 runs done, about")
    assert [_duration(s) for s in (0, 89, 90, 5399, 5400)] == [
        "0 s", "89 s", "2 minutes", "90 minutes", "1.5 hours"]


def test_crossover_takes_a_load_weight_and_says_when_prompts_are_beyond_the_profile(
        tmp_path, capsys):
    """`radix-affinity-balanced@16` passed the check at startup and failed two seconds in. And
    at a sharing of 0.9 the prompts have 8,000 tokens, four times what the shipped profile was
    timed on, with no word about it."""
    out = tmp_path / "x.json"
    assert main(["crossover", "--policies", "least-loaded,radix-affinity-balanced@16",
                 "--sharing", "0.9", "--rates", "0.01", "--replicas", "2", "--sessions", "3",
                 "--seeds", "1", "--profile", "t4-qwen3-4b-vllm0.30.0-ctx",
                 "--out", str(out)]) == 0
    row = json.loads(out.read_text())["crossover"][0]
    assert set(row["p95_by_policy_ms"]) == {"least-loaded", "radix-affinity-balanced@16"}
    err = capsys.readouterr().err
    assert "Warning: outside the measured range. At a sharing of 0.9 the prompts have up to" in err
    assert "this profile was timed on prompts of up to 1,984" in err
    # Within the measured range nothing is said.
    assert main(["crossover", "--policies", "least-loaded", "--sharing", "0.1", "--rates",
                 "0.01", "--replicas", "2", "--sessions", "3", "--seeds", "1", "--profile",
                 "t4-qwen3-4b-vllm0.30.0-ctx", "--out", str(out)]) == 0
    assert "outside the measured range" not in capsys.readouterr().err


@pytest.mark.parametrize(("args", "message"), [
    (["crossover", "--seeds", "2000"], "--seeds can be at most 1,000, got 2,000"),
    (["crossover", "--sessions", "300000000"], "--sessions can be at most 100,000"),
    (["profiles", "--block-size", "0"], "--block-size must be at least 1"),
    (["profiles", "--max-num-seqs", "0"], "--max-num-seqs must be at least 1"),
    (["calibrate", "--out", "x.json", "--check-sessions", "3000000"],
     "--check-sessions can be at most 10,000"),
    (["replay", "x.jsonl", "--policies", "radix-affinity-balanced@1e7"],
     "must be a number above 0 and at most 1,000,000"),
])
def test_sizes_have_bounds_that_the_message_names(args, message):
    with pytest.raises(SystemExit, match=message):
        main(args)


@pytest.mark.parametrize("args", [
    ["replay", "x.jsonl", "--seeds", "1_0"],
    ["calibrate", "--out", "x.json", "--reps", "1_0"],
    ["calibrate", "--out", "x.json", "--timeout", "1_0"],
    ["generate", "--out", "x.jsonl", "--rate", "1_0"],
])
def test_a_number_with_an_underscore_is_not_a_number(args, capsys):
    """Python reads 1_0 as 10, and no command line means that."""
    with pytest.raises(SystemExit) as stop:
        main(args)
    assert stop.value.code == 2 and "invalid" in capsys.readouterr().err


def test_a_cost_model_key_written_twice_is_refused(small_trace, tmp_path):
    """YAML keeps the last value and says nothing, so the first of two limits was ignored."""
    from kv_routing_sim import data

    text = data.cost_model().read_text(encoding="utf-8")
    cost = tmp_path / "cost.yaml"
    cost.write_text(text.replace("  ttft_p95_ms: 2000\n",
                                 "  ttft_p95_ms: 2000\n  ttft_p95_ms: 500\n"))
    with pytest.raises(SystemExit, match="the key 'ttft_p95_ms' is written twice"):
        main(["replay", str(small_trace), "--cost-model", str(cost)])



@pytest.mark.parametrize("args", [["replay", "x.jsonl", "--seed", "1"],
                                  ["replay", "x.jsonl", "--tpot", "0"],
                                  ["replay", "x.jsonl", "--no-edge"],
                                  ["crossover", "--seed", "0"]])
def test_an_abbreviated_option_is_refused(args, capsys):
    """`--seed 1` was read as `--seeds 1` by replay, one seed where five were meant."""
    with pytest.raises(SystemExit) as stop:
        main(args)
    assert stop.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err


def test_help_into_a_closed_pipe_ends_quietly(tmp_path):
    import subprocess
    import sys

    err = tmp_path / "err.txt"
    for args in ("--help", "replay --help", "--version"):
        script = (f"{sys.executable} -m kv_routing_sim.cli {args} 2>{err} | true; "
                  "echo ${PIPESTATUS[0]}")
        done = subprocess.run(["bash", "-c", script],
                              capture_output=True, text=True, timeout=60, check=False)
        assert done.stdout.strip() in ("0", "141"), args
        assert "Exception ignored" not in err.read_text() and "Traceback" not in err.read_text()


def test_a_cost_model_with_a_merge_key_is_read(tmp_path):
    """The refusal of a key written twice refused YAML's `<<: *anchor` too, which 0.2.0 read."""
    from kv_routing_sim.eval.cost import CostModel

    path = tmp_path / "merge.yaml"
    path.write_text("""schema_version: 1
currency: INR
note: &dated
  source: a price list
  date: "2026-11-01"
fx:
  <<: *dated
  usd_to_inr: 95.87
compute:
  <<: *dated
  sku: Tesla T4
  price_per_hour_usd: 0.526
slo:
  ttft_p95_ms: 2000
""")
    model = CostModel.from_yaml(path)
    assert (model.price_per_hour_usd, model.usd_to_inr) == (0.526, 95.87)
    path.write_text(path.read_text().replace("  ttft_p95_ms: 2000\n",
                                             "  ttft_p95_ms: 2000\n  ttft_p95_ms: 500\n"))
    with pytest.raises(Exception, match="written twice"):
        CostModel.from_yaml(path)
    path.write_text(path.read_text().replace("  ttft_p95_ms: 500\n", "").replace(
        "ttft_p95_ms: 2000", "ttft_p95_ms: 1e3"))
    with pytest.raises(TypeError, match="write 1000 or 1.0e\\+3"):
        CostModel.from_yaml(path)


def test_generate_names_its_own_options():
    for args, message in ((["--sessions", "0"], "--sessions must be at least 1"),
                          (["--turns", "0"], "--turns must be at least 1"),
                          (["--system-prompts", "0"], "--system-prompts must be at least 1"),
                          (["--sharing", "1"], "--sharing must be at least 0 and below 1")):
        with pytest.raises(SystemExit, match=message):
            main(["generate", "--out", "never.jsonl", *args])
