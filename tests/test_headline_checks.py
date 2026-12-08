"""The rules of the three headline checks (configs/headline_checks.yaml), on made-up numbers.

The rules are applied by `scripts/run_headline_checks.py`. These tests pin what "holds" means,
so that the script cannot be changed to pass after its results are seen.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


checks = _load("run_headline_checks")
CFG = yaml.safe_load((REPO / "configs" / "headline_checks.yaml").read_text(encoding="utf-8"))
BAL = "radix-affinity-balanced@16"


def test_a_count_is_the_fewest_replicas_on_which_every_seed_is_within_the_target():
    p95 = {1: [2500.0, 2100.0, 1900.0], 2: [1999.0, 2000.0, 1500.0], 3: [2001.0, 10.0, 10.0],
           4: [10.0, 10.0, 10.0]}
    assert checks.needed(p95, 2000.0, 17) == 2
    assert checks.needed(p95, 1000.0, 17) == 4
    assert checks.needed(p95, 5.0, 17) == 17


def _counts(sticky, rr, ll, bal):
    return {"session-sticky": sticky, "round-robin": rr, "least-loaded": ll, BAL: bal}


def test_d1_needs_all_three_parts():
    assert checks.decide_d1(_counts(5, 7, 10, 10))["holds"]
    assert checks.decide_d1(_counts(4, 8, 9, 17))["holds"]
    tie = checks.decide_d1(_counts(7, 7, 9, 9))  # a tie is not "fewer", and 7 is outside 4 to 6
    assert not tie["a_sticky_needs_the_fewest"] and not tie["holds"]
    wide = checks.decide_d1(_counts(3, 7, 9, 9))
    assert wide["a_sticky_needs_the_fewest"] and not wide["holds"]
    order = checks.decide_d1(_counts(5, 7, 7, 9))  # least-loaded must need more, not as many
    assert not order["c_least_loaded_and_balanced_need_more_than_round_robin"]


def _by_target(short, long):
    return {"short": {str(ms): _counts(*row) for ms, row in short.items()},
            "long_after_warmup": {str(ms): _counts(*row) for ms, row in long.items()}}


def test_d2_needs_sticky_never_beaten_and_no_cliff_between_two_and_four_seconds():
    steady = {1000: (8, 12, 17, 17), 2000: (5, 7, 10, 10), 4000: (4, 6, 8, 9)}
    assert checks.decide_d2(_by_target(steady, steady), CFG, 17)["holds"]
    beaten = {**steady, 4000: (5, 4, 8, 9)}
    got = checks.decide_d2(_by_target(beaten, steady), CFG, 17)
    assert got["a_cases"]["short@4000"] is False and not got["holds"]
    cliff = {**steady, 4000: (2, 6, 8, 9)}  # sticky falls by 3
    got = checks.decide_d2(_by_target(cliff, steady), CFG, 17)
    assert got["b_falls"]["session-sticky"] == 3 and not got["holds"]
    # A target that nothing holds says nothing about the order, and does not fail the test.
    nothing = {**steady, 1000: (17, 17, 17, 17)}
    got = checks.decide_d2(_by_target(nothing, nothing), CFG, 17)
    assert got["a_cases"]["short@1000"] == "not testable" and got["holds"]


def _rows(rr, ll):
    def row(share, tokens, seeds):
        return {"same_replica_share": share, "computed_tokens_per_request": tokens,
                "seeds_within_target": seeds}
    return {"round-robin": {str(n): row(*rr) for n in range(5, 13)},
            "least-loaded": {str(n): row(*ll) for n in range(5, 13)}}


def test_d3_needs_all_three_parts():
    assert checks.decide_d3(_rows((0.12, 300.0, 20), (0.05, 320.0, 3)), 2000.0)["holds"]
    same_share = checks.decide_d3(_rows((0.12, 300.0, 20), (0.12, 320.0, 3)), 2000.0)
    assert not same_share["a_least_loaded_returns_to_the_same_replica_less_often"]
    fewer_tokens = checks.decide_d3(_rows((0.12, 300.0, 20), (0.05, 290.0, 3)), 2000.0)
    assert not fewer_tokens["b_least_loaded_computes_more_prompt_tokens"]
    same_seeds = checks.decide_d3(_rows((0.12, 300.0, 20), (0.05, 320.0, 20)), 2000.0)
    assert not same_seeds["c_round_robin_holds_on_more_seeds_at_7"] and not same_seeds["holds"]


def test_the_registered_cell_and_sizes_are_the_ones_the_readme_names():
    assert CFG["cell"] == {"prompts": 1, "load": 2} and CFG["target_ms"] == 2000
    assert CFG["policies"] == ["session-sticky", "round-robin", "least-loaded", BAL]
    assert CFG["d1"] == {"sessions": 2000, "warmup_requests": 800, "prediction": "holds"}
    assert CFG["d2"]["targets_ms"] == [1000, 4000]
    assert CFG["d3"]["seeds"] == 20 and CFG["d3"]["replicas"] == list(range(5, 13))



def test_the_stored_results_give_the_verdicts_the_readme_states():
    """The rules above, applied again to the stored numbers, give the stored verdicts: D1 holds,
    D2 and D3 fail. A change to a rule after the run would show here."""
    import json

    stored = json.loads((REPO / "artifacts" / "results" / "headline_checks"
                         / "headline_checks.json").read_text(encoding="utf-8"))
    assert stored["git_dirty"] is False
    d1 = checks.decide_d1(stored["d1"]["counts"]["long_after_warmup"])
    d2 = checks.decide_d2(stored["d2"]["counts"], CFG, stored["not_met"])
    d3 = checks.decide_d3(stored["d3"]["rows"], CFG["target_ms"])
    assert (d1["holds"], d2["holds"], d3["holds"]) == (True, False, False)
    assert d1 == stored["d1"]["decision"] and d2 == stored["d2"]["decision"]
    assert d3 == stored["d3"]["decision"]
    assert d2["a_no_policy_needs_fewer_than_sticky"]
    assert d3["c_round_robin_holds_on_more_seeds_at_7"]
