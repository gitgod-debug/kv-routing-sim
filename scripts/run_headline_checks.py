#!/usr/bin/env python3
"""Three questions about the headline cell: trace length, other targets, least-loaded.

    python scripts/run_headline_checks.py
    # configs/headline_checks.yaml -> artifacts/results/headline_checks/

The cell is the one behind the README's session cost table: one shared prompt, 2 sessions a
second, calibration A, p95 time to first token at most 2,000 ms. D1 runs the same traffic ten times
as long, with and without a warm-up cut. D2 reads the same runs against targets of 1,000 and
4,000 ms. D3 runs round-robin and least-loaded on 20 seeds and records which replica served each
request. The predictions and the rules are in the config, written before any run. This script
applies them and tunes nothing.

The counts are T4 figures on generated traffic, like every count of the grid.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache, lru_cache
from itertools import pairwise
from typing import Any

import yaml

from kv_routing_sim.sim.cost_model import CostProfile, load_profile
from kv_routing_sim.sim.engine import run
from kv_routing_sim.traces.generator import AgenticWorkload

REPO = pathlib.Path(__file__).resolve().parents[1]
_CONFIG_PATH = REPO / "configs" / "headline_checks.yaml"
SHORT, LONG = "short", "long"
NAMES = {"session-sticky": "session-sticky", "round-robin": "round-robin",
         "least-loaded": "least-loaded", "radix-affinity-balanced@16": "balanced prefix-affinity"}


@lru_cache(maxsize=1)
def _cfg() -> dict[str, Any]:
    return yaml.safe_load(_CONFIG_PATH.read_text())


@lru_cache(maxsize=1)
def _grid() -> dict[str, Any]:
    return yaml.safe_load((REPO / _cfg()["grid_config"]).read_text())


@lru_cache(maxsize=1)
def _p5() -> dict[str, Any]:
    """The grid's own source for the session shape and the prompts."""
    return yaml.safe_load((REPO / _grid()["h2b_config"]).read_text())


@lru_cache(maxsize=1)
def _profile() -> CostProfile:
    return load_profile(REPO / _grid()["profile"])


@cache
def _trace(which: str):
    """The grid's traffic for the cell, or the same traffic with ten times the sessions."""
    cfg, p5 = _cfg(), _p5()
    spec = {**p5["session_shape"], "prefix_sharing_ratio": p5["h2b"]["sharing"],
            "n_shared_prefixes": cfg["cell"]["prompts"],
            "prefix_zipf_s": p5["h2b"]["prefix_zipf_s"]}
    if which == LONG:
        spec["n_sessions"] = cfg["d1"]["sessions"]
    return AgenticWorkload(**spec, arrival_rate=float(cfg["cell"]["load"])).generate()


def _split(label: str) -> tuple[str, dict[str, float] | None]:
    """"radix-affinity-balanced@16" is that policy with a load weight of 16."""
    policy, _, alpha = label.partition("@")
    return policy, ({"load_penalty": float(alpha)} if alpha else None)


def _count_job(key: tuple) -> tuple:
    """One run of D1: the p95 time to first token, the hit rate and how many requests it is over."""
    which, label, n, seed, warmup = key
    trace, _ = _trace(which)
    policy, kwargs = _split(label)
    r = run(trace, policy=policy, n_replicas=n, seed=seed, profile=_profile(),
            cache_model=_grid()["cache_model"], policy_kwargs=kwargs, warmup_requests=warmup)
    pct = r.ttft_percentiles()
    return key, {"p95_ms": pct["p95_ms"], "measured": pct["n"], "hit_rate": round(r.hit_rate, 6)}


def _why_job(key: tuple) -> tuple:
    """One run of D3: where follow-ups went, and how many prompt tokens were computed."""
    label, n, seed = key
    trace, _ = _trace(SHORT)
    policy, kwargs = _split(label)
    r = run(trace, policy=policy, n_replicas=n, seed=seed, profile=_profile(),
            cache_model=_grid()["cache_model"], policy_kwargs=kwargs, record_per_request=True)
    sessions = defaultdict(list)
    for request in trace:  # the trace is in arrival order, so each session's turns are too
        sessions[request.session_id].append(request.request_id)
    follow_ups = same = 0
    for turns in sessions.values():
        for before, after in pairwise(turns):
            follow_ups += 1
            same += r.per_request[before]["replica"] == r.per_request[after]["replica"]
    computed = sum(q.prompt_tokens - r.per_request[q.request_id]["cached_tokens"] for q in trace)
    return key, {"p95_ms": r.ttft_percentiles()["p95_ms"], "follow_ups": follow_ups,
                 "same_replica": same, "computed_tokens": computed, "requests": len(trace),
                 "hit_rate": round(r.hit_rate, 6)}


def _init_worker(config_path: str) -> None:
    global _CONFIG_PATH
    _CONFIG_PATH = pathlib.Path(config_path)
    for cached in (_cfg, _grid, _p5, _profile, _trace):
        cached.cache_clear()


def needed(p95_by_n: dict[int, list[float]], target_ms: float, not_met: int) -> int:
    """The fewest replicas on which every seed's p95 is within the target."""
    return next((n for n in sorted(p95_by_n) if all(p <= target_ms for p in p95_by_n[n])),
                not_met)


def decide_d1(counts: dict[str, int]) -> dict[str, Any]:
    sticky, rr = counts["session-sticky"], counts["round-robin"]
    a = all(sticky < counts[p] for p in counts if p != "session-sticky")
    b = sticky in (4, 5, 6) and rr in (6, 7, 8)
    c = counts["least-loaded"] > rr and counts["radix-affinity-balanced@16"] > rr
    return {"a_sticky_needs_the_fewest": a, "b_sticky_4_to_6_and_round_robin_6_to_8": b,
            "c_least_loaded_and_balanced_need_more_than_round_robin": c, "holds": a and b and c}


def decide_d2(counts: dict[str, dict[str, dict[str, int]]], cfg: dict[str, Any],
              not_met: int) -> dict[str, Any]:
    """`counts[trace][target][policy]`, with the targets as strings of milliseconds."""
    cases = {}
    for trace in (SHORT, "long_after_warmup"):
        for target in cfg["d2"]["targets_ms"]:
            by_policy = counts[trace][str(target)]
            if all(n == not_met for n in by_policy.values()):
                cases[f"{trace}@{target}"] = "not testable"
            else:
                cases[f"{trace}@{target}"] = by_policy["session-sticky"] == min(by_policy.values())
    a = all(v is not False for v in cases.values())
    at_2s, at_4s = counts[SHORT][str(cfg["target_ms"])], counts[SHORT]["4000"]
    falls = {p: at_2s[p] - at_4s[p] for p in at_2s}
    b = all(f <= 2 for f in falls.values())
    return {"a_no_policy_needs_fewer_than_sticky": a, "a_cases": cases,
            "b_no_count_falls_by_more_than_2_from_2s_to_4s": b, "b_falls": falls,
            "holds": a and b}


def decide_d3(rows: dict[str, dict[str, dict[str, float]]], target_ms: float) -> dict[str, Any]:
    """`rows[policy][replicas]` holds the means over seeds, with replicas as strings."""
    rr, ll = rows["round-robin"], rows["least-loaded"]
    tested = ("7", "8", "9", "10")
    a = all(ll[n]["same_replica_share"] < rr[n]["same_replica_share"] for n in tested)
    b = all(ll[n]["computed_tokens_per_request"] > rr[n]["computed_tokens_per_request"]
            for n in tested)
    c = rr["7"]["seeds_within_target"] > ll["7"]["seeds_within_target"]
    return {"a_least_loaded_returns_to_the_same_replica_less_often": a,
            "b_least_loaded_computes_more_prompt_tokens": b,
            "c_round_robin_holds_on_more_seeds_at_7": c, "holds": a and b and c,
            "target_ms": target_ms}


def render(payload: dict[str, Any]) -> str:
    cfg, d1, d2, d3 = payload["config"], payload["d1"], payload["d2"], payload["d3"]
    policies = cfg["policies"]

    def verdict(holds: bool) -> str:
        return "held" if holds else "failed"

    def shown(n: int) -> str:
        return f"not on {payload['not_met'] - 1}" if n == payload["not_met"] else str(n)

    lines = [
        "# Three questions about the headline cell",
        "",
        (f"Shared prompts: {cfg['cell']['prompts']}. Load: {cfg['cell']['load']} sessions a "
         f"second. Calibration A. Target: p95 time to first token at most {cfg['target_ms']:,} "
         "ms. Registered in "
         "`configs/headline_checks.yaml` before any run. Made by "
         f"`scripts/run_headline_checks.py`, generated `{payload['date_utc']}` at "
         f"`{payload['git_sha']}`{' (dirty tree)' if payload['git_dirty'] else ''}. These are "
         "simulated T4 figures on generated traffic."),
        "",
        f"## D1. The same traffic, ten times as long: {verdict(d1['decision']['holds'])}",
        "",
        (f"The grid's trace has {d1['traces'][SHORT]['requests']:,} requests. The long one has "
         f"{d1['traces'][LONG]['requests']:,}, and the first {cfg['d1']['warmup_requests']:,} "
         "completions can be left out as a warm-up."),
        "",
        (f"| Policy | {d1['traces'][SHORT]['requests']:,} requests (the grid) | "
         f"{d1['traces'][LONG]['requests']:,} requests | "
         f"{d1['traces'][LONG]['requests']:,}, warm-up left out |"),
        "|---|---:|---:|---:|",
    ]
    lines += [f"| {NAMES[p]} | {shown(d1['counts'][SHORT][p])} | {shown(d1['counts'][LONG][p])} | "
              f"{shown(d1['counts']['long_after_warmup'][p])} |" for p in policies]
    dec = d1["decision"]
    lines += [
        "",
        (f"(a) Session-sticky needs the fewest: {verdict(dec['a_sticky_needs_the_fewest'])}. "
         "(b) Session-sticky on 4 to 6 GPUs and round-robin on 6 to 8: "
         f"{verdict(dec['b_sticky_4_to_6_and_round_robin_6_to_8'])}. "
         "(c) Least-loaded and balanced prefix-affinity each need more than round-robin: "
         f"{verdict(dec['c_least_loaded_and_balanced_need_more_than_round_robin'])}."),
        "",
        f"## D2. Other targets: {verdict(d2['decision']['holds'])}",
        "",
        ("GPUs needed at each target, on the grid's trace and on the long one with the warm-up "
         "left out."),
        "",
        ("| Policy | 1,000 ms | 2,000 ms | 4,000 ms | 1,000 ms, long | 2,000 ms, long | "
         "4,000 ms, long |"),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in policies:
        cells = [shown(d2["counts"][t][str(ms)][p]) for t in (SHORT, "long_after_warmup")
                 for ms in (1000, 2000, 4000)]
        lines.append(f"| {NAMES[p]} | " + " | ".join(cells) + " |")
    dec = d2["decision"]
    untestable = [k for k, v in dec["a_cases"].items() if v == "not testable"]
    lines += [
        "",
        ("(a) At 1,000 ms and at 4,000 ms no policy needs fewer GPUs than session-sticky: "
         f"{verdict(dec['a_no_policy_needs_fewer_than_sticky'])}"
         + (f" ({len(untestable)} of {len(dec['a_cases'])} cases could not be tested, because "
            "no policy holds that target)" if untestable else "") + ". "
         "(b) From 2,000 ms to 4,000 ms no count falls by more than 2: "
         f"{verdict(dec['b_no_count_falls_by_more_than_2_from_2s_to_4s'])}."),
        "",
        f"## D3. Least-loaded against round-robin: {verdict(d3['decision']['holds'])}",
        "",
        (f"Means over {cfg['d3']['seeds']} router seeds, on the grid's trace. A follow-up is a "
         "session's second, third or fourth request. The replay is open-loop: a follow-up arrives "
         f"{payload['think_time_s']:g} s after the turn before it, whether or not that turn has "
         "finished."),
        "",
        ("| GPUs | Follow-ups on the replica of the turn before: round-robin | least-loaded | "
         "Prompt tokens computed per request: round-robin | least-loaded | "
         "Seeds within the target: round-robin | least-loaded |"),
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in cfg["d3"]["replicas"]:
        rr, ll = d3["rows"]["round-robin"][str(n)], d3["rows"]["least-loaded"][str(n)]
        lines.append(
            f"| {n} | {rr['same_replica_share']:.1%} | {ll['same_replica_share']:.1%} | "
            f"{rr['computed_tokens_per_request']:,.0f} | {ll['computed_tokens_per_request']:,.0f} "
            f"| {rr['seeds_within_target']} of {cfg['d3']['seeds']} | "
            f"{ll['seeds_within_target']} of {cfg['d3']['seeds']} |")
    dec = d3["decision"]
    lines += [
        "",
        ("At 7, 8, 9 and 10 GPUs: (a) least-loaded sends fewer follow-ups to the replica of the "
         "turn before: "
         f"{verdict(dec['a_least_loaded_returns_to_the_same_replica_less_often'])}. "
         "(b) Least-loaded computes more prompt tokens per request: "
         f"{verdict(dec['b_least_loaded_computes_more_prompt_tokens'])}. "
         "(c) At 7 GPUs round-robin holds the target on more seeds: "
         f"{verdict(dec['c_round_robin_holds_on_more_seeds_at_7'])}."),
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    global _CONFIG_PATH
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=pathlib.Path, default=_CONFIG_PATH)
    ap.add_argument("--out", type=pathlib.Path,
                    default=REPO / "artifacts" / "results" / "headline_checks")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    _CONFIG_PATH = args.config.resolve()
    _init_worker(str(_CONFIG_PATH))
    cfg, grid = _cfg(), _grid()
    replicas, seeds, policies = cfg["replicas"], cfg["seeds"], cfg["policies"]
    not_met = max(replicas) + 1
    target = float(cfg["target_ms"])
    warmup = cfg["d1"]["warmup_requests"]

    sys.path.insert(0, str(REPO / "scripts"))
    from _spike_common import results_header

    # Taken before the runs, so the header describes the tree that produced the numbers.
    payload = results_header("scripts/run_headline_checks.py", seed=0, hardware_path="cpu-only",
                             extra={"config": cfg})
    variants = [(SHORT, 0), (LONG, 0), (LONG, warmup)]
    count_jobs = [(which, p, n, s, w) for which, w in variants for p in policies
                  for n in replicas for s in seeds]
    why_jobs = [(p, n, s) for p in cfg["d3"]["policies"] for n in cfg["d3"]["replicas"]
                for s in range(cfg["d3"]["seeds"])]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                             initargs=(str(_CONFIG_PATH),)) as ex:
        counted = dict(ex.map(_count_job, count_jobs, chunksize=2))
        why = dict(ex.map(_why_job, why_jobs, chunksize=4))
    runtime = time.time() - t0
    print(f"{len(count_jobs) + len(why_jobs)} runs in {runtime:.0f}s on {args.workers} workers")

    names = {(SHORT, 0): SHORT, (LONG, 0): LONG, (LONG, warmup): "long_after_warmup"}
    p95: dict[str, dict[str, dict[int, list[float]]]] = {v: {p: {} for p in policies}
                                                         for v in names.values()}
    hit: dict[str, dict[str, dict[int, float]]] = {v: {p: {} for p in policies}
                                                   for v in names.values()}
    for (which, p, n, _s, w), row in counted.items():
        p95[names[(which, w)]][p].setdefault(n, []).append(row["p95_ms"])
    for variant, (which, w) in ((v, k) for k, v in names.items()):
        for p in policies:
            for n in replicas:
                rates = [counted[(which, p, n, s, w)]["hit_rate"] for s in seeds]
                hit[variant][p][n] = round(sum(rates) / len(rates), 4)

    def counts_at(ms: float) -> dict[str, dict[str, int]]:
        return {v: {p: needed(p95[v][p], ms, not_met) for p in policies} for v in p95}

    at_target = counts_at(target)
    # Guard: the short trace is the grid's own cell, so its counts must be the stored ones.
    stored = json.loads((REPO / "artifacts" / "results" / "h2b_c2" / "h2b_c2.json").read_text())
    want = stored["required_replicas"][str(cfg["cell"]["prompts"])][str(cfg["cell"]["load"])]
    for p in policies:
        if at_target[SHORT][p] != want[p]:
            raise SystemExit(f"error: {p} needs {at_target[SHORT][p]} replicas on the grid's "
                             f"trace here, and {want[p]} in the stored grid. The code or a "
                             "config drifted; nothing is written.")
    print("the short trace reproduces the stored counts of this cell")

    targets = sorted({*cfg["d2"]["targets_ms"], cfg["target_ms"]})
    by_target = {v: {str(ms): {p: needed(p95[v][p], ms, not_met) for p in policies}
                     for ms in targets} for v in p95}
    orders = {v: {ms: sorted(policies, key=lambda p, c=c: (c[p], policies.index(p)))
                  for ms, c in by_ms.items()} for v, by_ms in by_target.items()}

    rows: dict[str, dict[str, dict[str, float]]] = {}
    for p in cfg["d3"]["policies"]:
        rows[p] = {}
        for n in cfg["d3"]["replicas"]:
            runs = [why[(p, n, s)] for s in range(cfg["d3"]["seeds"])]
            rows[p][str(n)] = {
                "same_replica_share": round(sum(r["same_replica"] for r in runs)
                                            / sum(r["follow_ups"] for r in runs), 6),
                "computed_tokens_per_request": round(sum(r["computed_tokens"] for r in runs)
                                                     / sum(r["requests"] for r in runs), 3),
                "hit_rate": round(sum(r["hit_rate"] for r in runs) / len(runs), 6),
                "p95_ms_mean": round(sum(r["p95_ms"] for r in runs) / len(runs), 3),
                "p95_ms_by_seed": [r["p95_ms"] for r in runs],
                "seeds_within_target": sum(r["p95_ms"] <= target for r in runs),
            }

    short_report, long_report = _trace(SHORT)[1], _trace(LONG)[1]
    payload.update({
        "not_met": not_met,
        "think_time_s": _p5()["session_shape"]["think_time_s"],
        "profile": _profile().provenance(),
        "cache_model": grid["cache_model"],
        "d1": {"traces": {SHORT: short_report, LONG: long_report},
               "p95_ms_by_seed": {v: {p: {str(n): vals for n, vals in sorted(by_n.items())}
                                      for p, by_n in by_p.items()} for v, by_p in p95.items()},
               "hit_rate": {v: {p: {str(n): h for n, h in sorted(by_n.items())}
                                for p, by_n in by_p.items()} for v, by_p in hit.items()},
               "counts": at_target,
               "decision": decide_d1(at_target["long_after_warmup"])},
        "d2": {"counts": by_target, "order": orders,
               "decision": decide_d2(by_target, cfg, not_met)},
        "d3": {"rows": rows, "decision": decide_d3(rows, target)},
        "n_simulator_runs": len(count_jobs) + len(why_jobs),
        "runtime_s": round(runtime, 1),
    })
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "headline_checks.json").write_text(json.dumps(payload, indent=2) + "\n",
                                                   encoding="utf-8")
    (args.out / "report.md").write_text(render(payload), encoding="utf-8")
    for name in ("d1", "d2", "d3"):
        print(f"{name.upper()}: {'holds' if payload[name]['decision']['holds'] else 'fails'}")
    print(f"wrote {args.out / 'headline_checks.json'} and report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
