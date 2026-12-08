"""Builds notebooks/c5_calibrate_0_2_1_t4.ipynb. Called by scripts/c5_prepare.py, not run alone.

C5 is C1's notebook run again with the wheel of release 0.2.1: the same engine, flags, seed and
check. The cells are C1's, taken from `_c1_notebook` as they are, with three changes: the
introduction and the run notes are C5's, the results go to `c5_results`, and the verdict adds rule
C5c, which reads two facts that only 0.2.1 records (each decode cell's `requests_timed`, and the
measured network round trip). C1's template is the record of C1 and is not changed.
"""

from __future__ import annotations

from typing import Any

import _c1_notebook as c1

INTRO = """
# C5 — `kvsim calibrate` of release 0.2.1 on a real GPU

**What this is.** C1's run again, with the wheel of release 0.2.1. Release 0.2.1 added guards to
`kvsim calibrate` that were tested only against scripted and mock engines: a stream held back by a
proxy, requests of a decode cell that never decode all at once, token counters against tokens
sent, a gate on the prefill fit, cold prompts found cached, the network round trip taken off every
time to first token. C5 asks whether a healthy vLLM **@@VLLM@@** on a T4 serving **@@MODEL@@**
passes them all, and whether the result is still C1's.

The rules were committed before this notebook ran (`configs/c5_calibrate_0_2_1.yaml`). **C5 holds
only if all three hold:**

| | Rule | Prediction |
|---|---|---|
| **C5a** | `kvsim calibrate` exits 0: no guard stops the run, the check is within 5% **and** all @@CHECK_N@@ requests' cached tokens equal the model's | exact: hit rate **@@PRED_HIT@@** (@@PRED_HITS@@ of @@PRED_QUERIES@@ tokens), as in C1 |
| **C5b** | the KV capacity it reads equals the engine log's `GPU KV cache size` ÷ @@BLOCK_SIZE@@ | equal |
| **C5c** | every decode cell is timed on all its requests, and the network round trip is under 10 ms | yes |

Reported, not tested: the fitted timings against C1's, the stream figures of every decode cell,
and the wall-clock time.

The command comes from the package's wheel, **embedded in this notebook** (sha256 `@@WHEEL_SHA_SHORT@@…`,
built from commit `@@GIT_SHA@@`), so this runs exactly the committed code.
"""

HOW_TO_RUN = c1.HOW_TO_RUN.replace("c1_results.zip", "c5_results.zip")

C5C = r'''
_cells = (PROFILE or {}).get("_source", {}).get("decode_cells", [])
_net = (PROFILE or {}).get("_source", {}).get("network_round_trip_s")
C5C = bool(_cells and all(c.get("requests_timed") == c["batch"] for c in _cells)
           and _net is not None and _net < 0.010)
'''


def _verdict() -> str:
    text = c1.VERDICT_CELL
    head, sep, tail = text.partition("C1 = {")
    if not sep:
        raise SystemExit("error: C1's verdict cell changed; update _c5_notebook.py")
    tail = (tail.replace('"holds": C1A and C1B,', '"holds": C1A and C1B and C5C,\n    "c5c": C5C,'
                         '\n    "network_round_trip_s": _net,\n    "decode_cells": _cells,')
            .replace('"c1.json"', '"c5.json"').replace('"c1_results.zip"', '"c5_results.zip"')
            .replace("C1a  calibrated, every request equal", "C5a  calibrated, every request equal")
            .replace("C1b  capacity read = engine log", "C5b  capacity read = engine log")
            .replace("==> C1 ", "==> C5 ").replace("bring back c1_results.zip",
                                                   "bring back c5_results.zip"))
    tail = tail.replace('print(f"prediction matches the registration',
                        'print(f"C5c  every cell timed on all, network {_net} s ... '
                        '{\'✅\' if C5C else \'⛔\'}")\nprint(f"prediction matches the registration')
    return head + C5C + sep + tail


def build_notebook(cfg: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """C1's notebook with C5's introduction, run notes, results folder and verdict."""
    saved = (c1.INTRO, c1.HOW_TO_RUN, c1.CONFIG_CELL, c1.VERDICT_CELL)
    try:
        c1.INTRO, c1.HOW_TO_RUN = INTRO, HOW_TO_RUN
        c1.CONFIG_CELL = c1.CONFIG_CELL.replace('OUT_DIR = "c1_results"', 'OUT_DIR = "c5_results"')
        c1.VERDICT_CELL = _verdict()
        return c1.build_notebook(cfg, **kwargs)
    finally:
        c1.INTRO, c1.HOW_TO_RUN, c1.CONFIG_CELL, c1.VERDICT_CELL = saved
