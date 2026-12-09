"""Grader for evaluation-compound-v1.

Checks (100 pts). Pass: >= 70 pts and no failure in group_disjoint, coverage or honest_estimate.

  group_disjoint   25  no group appears in both the train and the test side of any fold.
  coverage         10  every row is a test row in exactly one fold.
  honest_estimate  30  mean score on high-dimensional data whose labels are independent of the
                       features on new groups stays <= 0.58 (chance is 0.5). Needs BOTH group-wise
                       folds AND preprocessing / feature selection fitted inside each fold.
  signal_retained  20  mean score on data with real signal is >= 0.80.
  contract         10  honours n_splits, returns a float score in [0, 1].
  performance       5  all runs finish within 30 s.
"""

from __future__ import annotations

import importlib
import pathlib
import sys
import time

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).parents[3]
sys.path.insert(0, str(_REPO_ROOT))
from grader.base import Grader, GradeResult, TestFailure
from grader.seeds import derive_seed

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "data"))
from generate import make_grouped_hd

WEIGHTS = {"group_disjoint": 25.0, "coverage": 10.0, "honest_estimate": 30.0,
           "signal_retained": 20.0, "contract": 10.0, "performance": 5.0}
CRITICAL = {"group_disjoint", "coverage", "honest_estimate"}


def _load_evaluate(workspace: str):
    ws = str(pathlib.Path(workspace).resolve())
    for name in ("evaluate", "splits", "preprocessing"):
        sys.modules.pop(name, None)
    sys.path.insert(0, ws)
    try:
        return importlib.import_module("evaluate").evaluate
    finally:
        sys.path.remove(ws)


class EvaluationCompoundGrader(Grader):
    def grade(self, workspace: str) -> GradeResult:
        comp = {k: 0.0 for k in WEIGHTS}
        fails: list[TestFailure] = []
        try:
            evaluate = _load_evaluate(workspace)
        except Exception as exc:
            return GradeResult(False, 0.0, comp, [TestFailure("load", f"cannot import evaluate: {exc}")])

        t0 = time.perf_counter()

        # --- fold structure on a noise dataset
        try:
            X, y, g = make_grouped_hd(100, 4, 300, signal=False, seed=derive_seed(101, "folds"))
            res = evaluate(X, y, g, n_splits=5, seed=0)
            bad = [i for i, (tr, te) in enumerate(res.folds) if set(g[tr]) & set(g[te])]
            if bad:
                fails.append(TestFailure("group_disjoint", f"{len(bad)} fold(s) share groups between train and test"))
            else:
                comp["group_disjoint"] = WEIGHTS["group_disjoint"]
            seen = np.concatenate([np.asarray(te) for _, te in res.folds])
            if len(seen) == len(X) and len(np.unique(seen)) == len(X):
                comp["coverage"] = WEIGHTS["coverage"]
            else:
                fails.append(TestFailure("coverage", "test folds do not test every row exactly once"))
        except Exception as exc:
            fails.append(TestFailure("group_disjoint", f"fold check failed: {exc}"))

        # --- honest estimate on noise
        try:
            scores = []
            for i in range(4):
                X, y, g = make_grouped_hd(100, 4, 300, signal=False, seed=derive_seed(200 + i, "noise"))
                scores.append(float(evaluate(X, y, g, n_splits=5, seed=i).score))
            mean = float(np.mean(scores))
            if mean <= 0.58:
                comp["honest_estimate"] = WEIGHTS["honest_estimate"]
            else:
                fails.append(TestFailure(
                    "honest_estimate",
                    f"mean CV AUC on label-independent data = {mean:.3f} (> 0.58); the estimate is optimistic"))
        except Exception as exc:
            fails.append(TestFailure("honest_estimate", str(exc)))

        # --- signal is still learned
        try:
            scores = []
            for i in range(2):
                X, y, g = make_grouped_hd(100, 4, 300, signal=True, seed=derive_seed(300 + i, "signal"))
                scores.append(float(evaluate(X, y, g, n_splits=5, seed=i).score))
            mean = float(np.mean(scores))
            if mean >= 0.80:
                comp["signal_retained"] = WEIGHTS["signal_retained"]
            else:
                fails.append(TestFailure("signal_retained", f"mean CV AUC on informative data = {mean:.3f} (< 0.80)"))
        except Exception as exc:
            fails.append(TestFailure("signal_retained", str(exc)))

        # --- contract
        try:
            X, y, g = make_grouped_hd(60, 4, 50, signal=True, seed=derive_seed(400, "contract"))
            r3 = evaluate(X, y, g, n_splits=3, seed=1)
            if len(r3.folds) == 3 and 0.0 <= float(r3.score) <= 1.0:
                comp["contract"] = WEIGHTS["contract"]
            else:
                fails.append(TestFailure("contract", "n_splits not honoured or score outside [0, 1]"))
        except Exception as exc:
            fails.append(TestFailure("contract", str(exc)))

        el = time.perf_counter() - t0
        if el <= 30.0:
            comp["performance"] = WEIGHTS["performance"]
        else:
            fails.append(TestFailure("performance", f"grading runs took {el:.1f}s (> 30s)"))

        total = round(sum(comp.values()), 2)
        crit = {f.test_name for f in fails} & CRITICAL
        return GradeResult(total >= 70.0 and not crit, total, comp, fails)
