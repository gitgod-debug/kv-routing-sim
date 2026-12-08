#!/usr/bin/env python3
"""Prepare the C5 run: build the wheel, predict the cache check, and write the notebook.

    python scripts/c5_prepare.py
        # configs/c5_calibrate_0_2_1.yaml -> artifacts/results/c5_prereg/prediction.json
        #                                 -> notebooks/c5_calibrate_0_2_1_t4.ipynb

C1's preparation, with C5's config, outputs and notebook. Like C1's, it refuses a dirty tree: the
wheel in the notebook must be the committed code.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import _c5_notebook
import c1_prepare
from _spike_common import results_header

c1_prepare.CONFIG = REPO / "configs" / "c5_calibrate_0_2_1.yaml"
c1_prepare.OUT = REPO / "artifacts" / "results" / "c5_prereg" / "prediction.json"
c1_prepare.NOTEBOOK = REPO / "notebooks" / "c5_calibrate_0_2_1_t4.ipynb"
c1_prepare.CODE = ("src", "pyproject.toml", "configs/c5_calibrate_0_2_1.yaml",
                   "scripts/_c1_notebook.py", "scripts/_c5_notebook.py",
                   "scripts/_phase3_notebook.py", "scripts/c1_prepare.py", "scripts/c5_prepare.py")
c1_prepare.build_notebook = _c5_notebook.build_notebook
c1_prepare.results_header = lambda _script, **kwargs: results_header("scripts/c5_prepare.py",
                                                                   **kwargs)

_run = subprocess.run


def _wheel_from_a_clean_copy(cmd, *args, **kwargs):
    """Build the wheel from a copy of the committed tree (`git archive HEAD`).

    `pip wheel <repo>` builds in the repository's own build/ folder, which can hold files that
    another account wrote and this one cannot replace. The committed tree is what the dirty check
    guards, so the wheel is the same code. With --allow-dirty the source is still HEAD's.
    """
    if list(cmd[:4]) == [sys.executable, "-m", "pip", "wheel"] and cmd[4] == str(REPO):
        with tempfile.TemporaryDirectory() as tmp:
            tree = _run(["git", "archive", "HEAD"], cwd=REPO, capture_output=True,
                        check=True).stdout
            _run(["tar", "-x", "-C", tmp], input=tree, check=True)
            return _run([*cmd[:4], tmp, *cmd[5:]], *args, **kwargs)
    return _run(cmd, *args, **kwargs)


subprocess.run = _wheel_from_a_clean_copy

if __name__ == "__main__":
    raise SystemExit(c1_prepare.main())
