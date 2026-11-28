"""Turn sweep points and an SLO into one policy, one replica count and a cost delta.

A recommendation from an uncalibrated profile carries a warning that its latency and rupee figures
are not predictions; only a calibrated profile supports absolute figures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .pareto import Point, frontier


@dataclass(frozen=True, slots=True)
class Recommendation:
    chosen: Point | None
    baseline: Point | None
    reason: str
    inr_delta_pct: float | None
    replica_delta: int | None
    calibrated: bool
    frontier_size: int
    # Other policies that meet the SLO on the same number of replicas. The cost gap between them is
    # throughput noise, so they are reported as ties rather than hidden behind the pick.
    tied_with: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "recommended": self.chosen.as_dict() if self.chosen else None,
            "baseline": self.baseline.as_dict() if self.baseline else None,
            "reason": self.reason,
            "inr_delta_pct_vs_baseline": (
                round(self.inr_delta_pct, 2) if self.inr_delta_pct is not None else None
            ),
            "replica_delta_vs_baseline": self.replica_delta,
            "frontier_size": self.frontier_size,
            "calibrated": self.calibrated,
            "tied_with": list(self.tied_with),
        }
        if not self.calibrated:
            out["WARNING"] = (
                "UNCALIBRATED. The latency and rupee figures are shapes from an unmeasured cost "
                "profile, not predictions for any real fleet. The recommended policy and replica "
                "count depend on the hardware too: the full ranking of policies changes with it. "
                "Measure your own profile with kvsim calibrate."
            )
        return out


def recommend(
    points: list[Point], *, baseline_policy: str = "round-robin", slo: str = "p95 TTFT SLO",
    gpus_per_instance: int = 1, by_fleet: bool = False,
    limits_ms: tuple[float, float | None] | None = None,
) -> Recommendation:
    """Pick the cheapest configuration that meets the SLO, else the one with the lowest p95 TTFT.

    Args:
        slo: The SLO's name as used in the reason, normally `CostModel.slo_label`.
        gpus_per_instance: GPUs in one instance of the cost model. With more than one, an
            instance is paid for whole, so configurations on the same number of instances cost
            the same to run. The pick is then the fewest instances, and on them the fewest
            replicas: the rupee gap between such configurations only counts how many requests
            each kept within the SLO, and must not decide between 5 replicas and 7.
        by_fleet: Pick by the size of the fleet with one GPU in an instance too: the fewest
            replicas that meet the SLO. `kvsim replay` asks for this, because the rupees per
            1,000 requests that met the SLO can be lower on 41 replicas than on 39 by a tenth of
            a percent, when both meet it and the larger fleet only keeps a few more requests
            within it. The bill of 41 is 5% higher. Without it the pick is by those rupees, as
            the stored sweeps of this repository were made.
        limits_ms: The first-token limit and the per-token limit (or None). When no
            configuration meets the SLO, the one shown is then the one closest to both limits,
            not the one with the lowest first-token time.
    """
    front = frontier(points)
    calibrated = all(p.calibrated for p in points) and bool(points)
    whole = by_fleet or gpus_per_instance > 1

    def instances(p: Point) -> int:
        return -(-p.n_replicas // gpus_per_instance)

    if not points:
        return Recommendation(None, None, "no results", None, None, False, 0)

    # Three different cases: "no SLO was supplied" must not be reported as "nothing met the SLO".
    no_slo_defined = all(p.meets_slo is None for p in points)
    feasible = [p for p in points if p.meets_slo and p.inr_per_1k != float("inf")]
    ties: tuple[str, ...] = ()

    if no_slo_defined:
        chosen = min(points, key=lambda p: (p.p95_ttft_ms, p.n_replicas))
        reason = (
            "no cost model supplied, so no SLO was applied and no rupee figure was computed — "
            "ranked by p95 TTFT alone. Pass --cost-model to get a cost-ranked recommendation."
        )
    elif feasible and whole:
        chosen = min(feasible, key=lambda p: (instances(p), p.n_replicas, p.inr_per_1k,
                                              p.p95_ttft_ms))
        reason = (f"fewest instances meeting the {slo}, and the fewest replicas on them"
                  if gpus_per_instance > 1 else f"fewest replicas meeting the {slo}")
        ties = tuple(sorted({p.policy for p in feasible
                             if instances(p) == instances(chosen) and p.policy != chosen.policy}))
    elif feasible:
        chosen = min(feasible, key=lambda p: (p.inr_per_1k, p.n_replicas, p.p95_ttft_ms))
        reason = f"cheapest configuration meeting the {slo}"
        ties = tuple(sorted({p.policy for p in feasible
                             if p.n_replicas == chosen.n_replicas and p.policy != chosen.policy}))
    elif limits_ms is not None:
        # An SLO was given and nothing met it: say so rather than relax the constraint. With
        # two limits, the lowest first-token time can be a fleet far beyond the other limit.
        def beyond(p: Point) -> float:
            """How far the worse of the two times is from its limit, as a ratio."""
            ratios = [p.p95_ttft_ms / limits_ms[0]]
            if limits_ms[1] is not None and p.p95_tpot_ms == p.p95_tpot_ms:  # not NaN
                ratios.append(p.p95_tpot_ms / limits_ms[1])
            return max(ratios)

        chosen = min(points, key=lambda p: (beyond(p), p.n_replicas, p.p95_ttft_ms))
        reason = (
            f"NO configuration met the {slo} — showing the one closest to it. "
            "Either the SLO is too tight for this workload or the fleet needs more replicas "
            "than were swept."
        )
    else:
        chosen = min(points, key=lambda p: (p.p95_ttft_ms, p.n_replicas))
        reason = (
            f"NO configuration met the {slo} — showing the lowest-p95 option. "
            "Either the SLO is too tight for this workload or the fleet needs more replicas "
            "than were swept."
        )

    base_candidates = [p for p in points if p.policy == baseline_policy]
    if not base_candidates:
        baseline = None
    elif whole:
        baseline = min(base_candidates, key=lambda p: (not p.meets_slo, instances(p),
                                                       p.n_replicas, p.inr_per_1k))
    else:
        baseline = min(base_candidates, key=lambda p: (not p.meets_slo, p.inr_per_1k,
                                                       p.n_replicas))

    inr_delta = None
    replica_delta = None
    base_ok = baseline is not None and baseline.inr_per_1k not in (0.0, float("inf"))
    if base_ok and chosen.inr_per_1k != float("inf"):
        inr_delta = (chosen.inr_per_1k - baseline.inr_per_1k) / baseline.inr_per_1k * 100.0
        replica_delta = chosen.n_replicas - baseline.n_replicas

    return Recommendation(
        chosen=chosen,
        baseline=baseline,
        reason=reason,
        inr_delta_pct=inr_delta,
        replica_delta=replica_delta,
        calibrated=calibrated,
        frontier_size=len(front),
        tied_with=ties,
    )
