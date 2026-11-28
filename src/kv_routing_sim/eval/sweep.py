"""Grid sweeps: every (policy, replica count) cell over several seeds, averaged into points.

Several seeds per cell matter because routing policies break ties at random, and the differences
between policies can be as small as the variation between seeds.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from ..policies import split
from ..sim.cost_model import UNCALIBRATED_DEFAULT, CostProfile
from ..sim.engine import run
from ..sim.metrics import RunResult
from ..traces.generator import AgenticWorkload
from ..traces.schema import NormalizedRequest
from .cost import CostModel
from .pareto import Point, to_point

RunCallback = Callable[[], None]
"""Called once after each simulation run finishes; used to report progress."""

OVER_CAPACITY_MS = 10_000.0
"""A p95 time to first token above this is a queue, not a latency: the fleet is over capacity."""


def sweep(
    trace: Sequence[NormalizedRequest],
    *,
    policies: Sequence[str],
    replica_counts: Sequence[int],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    profile: CostProfile = UNCALIBRATED_DEFAULT,
    cost: CostModel | None = None,
    trace_info: dict[str, Any] | None = None,
    on_run: RunCallback | None = None,
    policy_kwargs: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[Point], list[RunResult]]:
    """Run every (policy, replica count, seed) combination.

    Args:
        policies: Policy names. `radix-affinity-balanced@16` is that policy with a load weight of
            16, and its points carry that label.
        policy_kwargs: Options for a policy, by its name, such as
            {"smetric-local": {"ttft_slo_s": 0.5}}.

    Returns:
        One point per (policy, replica count) cell, averaged over seeds, and every raw result.
    """
    results: list[RunResult] = []
    points: list[Point] = []
    options = policy_kwargs or {}
    for label in policies:
        policy, own = split(label)
        kwargs = {**own, **(options.get(policy) or {})} or None
        for n in replica_counts:
            cell = []
            for seed in seeds:
                cell.append(run(trace, policy=policy, n_replicas=n, seed=seed, profile=profile,
                                trace_info=trace_info, policy_kwargs=kwargs))
                if on_run is not None:
                    on_run()
            results.extend(cell)
            point = average_points([to_point(r, cost) for r in cell])
            points.append(point if label == policy else replace(point, policy=label))
    return points, results


def average_points(pts: list[Point]) -> Point:
    """Average one cell's per-seed points into a single point.

    Percentiles are averaged across seeds rather than pooled: the result is the typical p95 of a
    run, not the p95 of a mixture of runs, which would understate run-to-run variation.
    """
    n = len(pts)
    finite = [p.inr_per_1k for p in pts if p.inr_per_1k != float("inf")]
    return Point(
        policy=pts[0].policy,
        n_replicas=pts[0].n_replicas,
        hit_rate=sum(p.hit_rate for p in pts) / n,
        p95_ttft_ms=sum(p.p95_ttft_ms for p in pts) / n,
        p50_ttft_ms=sum(p.p50_ttft_ms for p in pts) / n,
        inr_per_1k=(sum(finite) / len(finite)) if finite else float("inf"),
        throughput_rps=sum(p.throughput_rps for p in pts) / n,
        load_imbalance=sum(p.load_imbalance for p in pts) / n,
        # A cell meets the SLO only if every seed does; None means no SLO was defined.
        meets_slo=(
            None if any(p.meets_slo is None for p in pts) else all(p.meets_slo for p in pts)
        ),
        calibrated=pts[0].calibrated,
        p95_tpot_ms=sum(p.p95_tpot_ms for p in pts) / n,
    )


def longest_request(sharing: float, block_size: int) -> tuple[int, int]:
    """The longest prompt of the crossover traffic at one sharing ratio, alone and with its answer.

    One session is enough: every session has prompts of the same lengths.
    """
    one, _ = AgenticWorkload(n_sessions=1, prefix_sharing_ratio=sharing, block_size=block_size,
                             seed=0).generate()
    return (max(r.prompt_tokens for r in one),
            max(r.prompt_tokens + r.output_tokens for r in one))


def crossover_sweep(
    *,
    policies: Sequence[str],
    sharing_ratios: Sequence[float],
    arrival_rates: Sequence[float],
    n_replicas: int = 4,
    seeds: Sequence[int] = (0, 1, 2),
    n_sessions: int = 150,
    profile: CostProfile = UNCALIBRATED_DEFAULT,
) -> list[dict[str, Any]]:
    """Find the policy with the lowest p95 TTFT for each (prefix sharing, arrival rate) pair.

    The sharing axis reports the cross-session sharing the generator achieved, because reuse
    within a session is captured by session-sticky routing anyway and would hide the effect.
    The traffic is hashed in the profile's block size. A row is marked `over_capacity` when even
    its winner has a p95 above `OVER_CAPACITY_MS`: there the fleet only queues, and the winner
    is the policy that queues least.

    Raises:
        ValueError: a sharing ratio whose prompts one replica of the profile cannot hold. It is
            raised before any simulation, so that no finished cell is lost.
    """
    usable = (profile.kv_cache_blocks - 1) * profile.block_size
    for ratio in sharing_ratios:
        longest = longest_request(ratio, profile.block_size)[1]
        if longest > usable:
            raise ValueError(f"at a sharing of {ratio:g} the longest request has {longest:,} "
                             f"tokens with its answer, and one replica of this profile holds "
                             f"{usable:,}. Use a smaller sharing")
    rows: list[dict[str, Any]] = []
    for ratio in sharing_ratios:
        for rate in arrival_rates:
            trace, report = AgenticWorkload(
                n_sessions=n_sessions,
                prefix_sharing_ratio=ratio,
                arrival_rate=rate,
                seed=0,
                block_size=profile.block_size,
            ).generate()
            cell: dict[str, float] = {}
            for label in policies:
                policy, own = split(label)  # radix-affinity-balanced@16 carries its weight
                p95s = [
                    run(
                        trace, policy=policy, n_replicas=n_replicas, seed=s, profile=profile,
                        policy_kwargs=own or None,
                    ).ttft_percentiles()["p95_ms"]
                    for s in seeds
                ]
                cell[label] = sum(p95s) / len(p95s)
            winner = min(cell, key=lambda k: cell[k])
            rows.append(
                {
                    "requested_sharing": ratio,
                    "cross_session_sharing": report["achieved_cross_session_sharing"],
                    "arrival_rate": rate,
                    "n_replicas": n_replicas,
                    "p95_by_policy_ms": {k: round(v, 2) for k, v in cell.items()},
                    "winner_p95": winner,
                    "over_capacity": cell[winner] > OVER_CAPACITY_MS,
                }
            )
    return rows
