"""Map policy names to classes; the single source of truth for `--policies`."""

from __future__ import annotations

import inspect
import math

from .base import RoutingPolicy
from .consistent_hash_prefix import ConsistentHashPrefix
from .least_loaded import LeastLoaded
from .lmetric import LMetric
from .power_of_two import PowerOfTwo
from .radix_affinity import RadixAffinity
from .radix_affinity_balanced import RadixAffinityBalanced
from .round_robin import RoundRobin
from .session_sticky import SessionSticky
from .smetric_local import SMetricLocal

# Ordered from simplest to most sophisticated, the order results tables use.
REGISTRY: dict[str, type[RoutingPolicy]] = {
    RoundRobin.name: RoundRobin,
    LeastLoaded.name: LeastLoaded,
    PowerOfTwo.name: PowerOfTwo,
    ConsistentHashPrefix.name: ConsistentHashPrefix,
    RadixAffinity.name: RadixAffinity,
    RadixAffinityBalanced.name: RadixAffinityBalanced,
    SessionSticky.name: SessionSticky,
    # Published policies, requested by name rather than through `all`.
    LMetric.name: LMetric,
    SMetricLocal.name: SMetricLocal,
}

# `all` is a fixed set: stored experiment configs say `policies: all`, and growing the set would
# change what they run. A policy added later is named explicitly.
ALL = (
    RoundRobin.name,
    LeastLoaded.name,
    PowerOfTwo.name,
    ConsistentHashPrefix.name,
    RadixAffinity.name,
    RadixAffinityBalanced.name,
    SessionSticky.name,
)
BASELINE = RoundRobin.name  # what every delta is measured against


def _option_names() -> frozenset[str]:
    """Every option that some policy takes, and `profile`, which a run passes to all of them."""
    names = {"profile"}
    for cls in REGISTRY.values():
        for klass in cls.__mro__:
            init = klass.__dict__.get("__init__")
            if init is None or klass is object:
                continue
            names.update(p.name for p in inspect.signature(init).parameters.values()
                         if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
                         and p.name not in ("self", "n_replicas"))
    return frozenset(names)


OPTIONS = _option_names()


def build(name: str, n_replicas: int, **kwargs: object) -> RoutingPolicy:
    """Construct a policy by name.

    Raises:
        ValueError: an unknown name, or an option that no policy takes. A policy ignores another
            policy's option, so one set of options can be given to several. A name that none of
            them knows is a typo, and a typo must not run with the default in its place.
    """
    try:
        cls = REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown policy {name!r}. Available: {', '.join(REGISTRY)}") from None
    unknown = sorted(set(kwargs) - OPTIONS)
    if unknown:
        raise ValueError(f"unknown policy option {unknown[0]!r}. The policies take: "
                         f"{', '.join(sorted(OPTIONS - {'profile'}))}")
    return cls(n_replicas, **kwargs)


WEIGHTED = RadixAffinityBalanced.name
"""The policy whose load weight can be written after its name: `radix-affinity-balanced@16`."""


def split(label: str) -> tuple[str, dict[str, float]]:
    """Return a policy's name and the options that its label carries.

    `radix-affinity-balanced@16` is that policy with a load weight of 16: one queued request
    counts as 16 blocks of matched prefix. Every other label is a plain name with no options.

    Raises:
        ValueError: a weight on a policy that has none, or one that is not a number above 0.
    """
    name, at, weight = label.partition("@")
    if not at:
        return label, {}
    if name != WEIGHTED:
        raise ValueError(f"only {WEIGHTED} takes a load weight after @, got {label!r}")
    try:
        value = float(weight)
    except ValueError:
        value = float("nan")
    if not (math.isfinite(value) and 0 < value <= 1e6):
        raise ValueError(f"the load weight in {label!r} must be a number above 0 and at most "
                         f"1,000,000, as in {WEIGHTED}@16")
    return name, {"load_penalty": value}


def resolve(names: str | list[str]) -> list[str]:
    """Turn `all` or a comma-separated list into validated policy labels.

    `all` stands for the seven standard policies and can be given with others, as in
    `all,lmetric`. Names are read without regard to case, and a name given twice counts once.
    `radix-affinity-balanced@16` is kept as a label of its own (see `split`), written with the
    weight in its shortest form.
    """
    if isinstance(names, str):
        names = names.split(",")
    out: list[str] = []
    for given in names:
        label = given.strip().lower()
        if not label:
            continue
        name, options = split(label)
        if name != "all" and name not in REGISTRY:
            raise ValueError(f"unknown policy {given.strip()!r}. Available: "
                             f"{', '.join(REGISTRY)}, or all for the first {len(ALL)}")
        if options:
            label = f"{name}@{options['load_penalty']:g}"
        for known in (ALL if name == "all" else (label,)):
            if known not in out:
                out.append(known)
    return out
