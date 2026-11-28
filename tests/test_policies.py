"""Tests for the routing policies' choices, determinism and tie-breaking."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from kv_routing_sim import policies
from kv_routing_sim.policies.base import FleetState
from kv_routing_sim.traces.schema import NormalizedRequest

REQ = NormalizedRequest("r1", 0.0, (11, 22, 33, 44), 64, 20, "sess-A")


def _state(running, queued=None):
    return FleetState(len(running), list(running), list(queued or [0] * len(running)))


@pytest.mark.parametrize("name", policies.ALL)
def test_every_policy_returns_a_valid_replica(name):
    p = policies.build(name, 4)
    rng = random.Random(0)
    for _ in range(50):
        idx = p.choose(_state([1, 2, 3, 4]), REQ, rng)
        assert 0 <= idx < 4
        p.observe(idx, REQ)


@pytest.mark.parametrize("name", policies.ALL)
def test_every_policy_is_deterministic_given_a_seed(name):
    def run():
        p = policies.build(name, 4)
        rng = random.Random(7)
        out = []
        for _ in range(30):
            i = p.choose(_state([2, 0, 5, 1]), REQ, rng)
            p.observe(i, REQ)
            out.append(i)
        return out

    assert run() == run()


def test_ties_are_broken_randomly_not_by_index():
    """A min() over a list would always pick replica 0 and fabricate locality that is not there."""
    ll = policies.build("least-loaded", 4)
    counts = Counter(ll.choose(_state([0, 0, 0, 0]), REQ, random.Random(s)) for s in range(400))
    assert len(counts) == 4
    assert min(counts.values()) > 400 / 4 * 0.5  # roughly uniform, generously bounded


def test_round_robin_cycles():
    rr = policies.build("round-robin", 3)
    rng = random.Random(0)
    assert [rr.choose(_state([0, 0, 0]), REQ, rng) for _ in range(6)] == [0, 1, 2, 0, 1, 2]


def test_least_loaded_picks_the_least_loaded():
    ll = policies.build("least-loaded", 4)
    assert ll.choose(_state([5, 5, 1, 5]), REQ, random.Random(0)) == 2


def test_radix_affinity_follows_the_prefix_over_the_load():
    """Locality wins over load, the behaviour that makes H2's crossover possible."""
    p = policies.build("radix-affinity", 4)
    p.observe(3, REQ)
    assert p.choose(_state([0, 0, 0, 99]), REQ, random.Random(0)) == 3


def test_radix_affinity_tracks_multiple_owners_per_block():
    """A block lives on every replica that served it; exclusive ownership would make the router
    thrash."""
    p = policies.build("radix-affinity", 4)
    p.observe(1, REQ)
    p.observe(2, REQ)
    chosen = {p.choose(_state([0, 0, 0, 0]), REQ, random.Random(s)) for s in range(40)}
    assert chosen <= {1, 2}
    assert len(chosen) == 2  # both are valid targets; it does not collapse onto one


def test_radix_affinity_spreads_unseen_prefixes():
    p = policies.build("radix-affinity", 4)
    unseen = NormalizedRequest("r2", 0.0, (777, 888), 64, 20, "sess-B")
    assert p.choose(_state([9, 0, 9, 9]), unseen, random.Random(0)) == 1


def test_session_sticky_is_sticky_and_falls_back_when_anonymous():
    p = policies.build("session-sticky", 4)
    rng = random.Random(0)
    first = p.choose(_state([0, 0, 0, 0]), REQ, rng)
    assert all(p.choose(_state([9, 9, 9, 9]), REQ, rng) == first for _ in range(10))

    anon = NormalizedRequest("r3", 0.0, (1, 2), 64, 20, None)
    assert p.choose(_state([5, 5, 0, 5]), anon, rng) == 2


def test_consistent_hash_sends_identical_prefixes_to_one_replica():
    p = policies.build("consistent-hash-prefix", 4)
    rng = random.Random(0)
    picks = {p.choose(_state([0, 0, 0, 0]), REQ, rng) for _ in range(20)}
    assert len(picks) == 1


def test_unknown_policy_fails_loudly():
    with pytest.raises(ValueError, match="unknown policy"):
        policies.build("does-not-exist", 4)
    with pytest.raises(ValueError, match="unknown policy 'nope'"):
        policies.resolve(["round-robin", "nope"])
    assert policies.resolve("all") == list(policies.ALL)


def test_an_option_that_no_policy_takes_is_refused():
    """A mistyped option was accepted and ignored, and the run used the default in its place."""
    with pytest.raises(ValueError, match="unknown policy option 'load_penality'. The policies "
                                         "take: block_size, hit_ratio, index, key_blocks, "
                                         "load_penalty"):
        policies.build("radix-affinity-balanced", 4, load_penality=16)
    # One set of options may go to several policies: each ignores what is another's.
    assert policies.build("session-sticky", 4, load_penalty=16).n_replicas == 4
    assert policies.build("radix-affinity-balanced", 4, load_penalty=16).load_penalty == 16


def test_all_can_be_given_with_other_policies_and_names_ignore_case():
    """`--policies all,lmetric` was refused as an unknown policy called "all"."""
    assert policies.resolve("all") == list(policies.ALL)
    assert policies.resolve("all,lmetric") == [*policies.ALL, "lmetric"]
    assert policies.resolve(" Round-Robin , ALL ") == list(policies.ALL)
    assert policies.resolve("session-sticky,round-robin,session-sticky") == [
        "session-sticky", "round-robin"]
    assert policies.resolve(" , ") == []
    with pytest.raises(ValueError) as caught:
        policies.resolve("round_robin")
    assert str(caught.value) == (
        "unknown policy 'round_robin'. Available: round-robin, least-loaded, power-of-two, "
        "consistent-hash-prefix, radix-affinity, radix-affinity-balanced, session-sticky, "
        "lmetric, smetric-local, or all for the first 7")


def test_a_load_weight_can_follow_the_balanced_policys_name():
    assert policies.split("radix-affinity-balanced@16") == ("radix-affinity-balanced",
                                                            {"load_penalty": 16.0})
    assert policies.split("session-sticky") == ("session-sticky", {})
    # The label is kept in one form, so the same weight written two ways is one policy.
    assert policies.resolve("radix-affinity-balanced@16.0,RADIX-AFFINITY-BALANCED@16") == [
        "radix-affinity-balanced@16"]
    assert policies.resolve("all,radix-affinity-balanced@0.5")[-1] == "radix-affinity-balanced@0.5"
    for bad, message in (("session-sticky@2", "only radix-affinity-balanced takes a load weight"),
                         ("radix-affinity-balanced@", "must be a number above 0"),
                         ("radix-affinity-balanced@0", "must be a number above 0"),
                         ("radix-affinity-balanced@nan", "must be a number above 0"),
                         ("radix-affinity-balanced@1e9", "must be a number above 0")):
        with pytest.raises(ValueError, match=message):
            policies.resolve(bad)
