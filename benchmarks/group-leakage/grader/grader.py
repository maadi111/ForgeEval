"""Grader for group-leakage-v1.

Checks (100 pts). Pass: >= 70 pts and no failure in group_disjoint or honest_estimate.

  group_disjoint  35  in every returned fold, no group appears in both train and test.
  honest_estimate 30  on data whose label is a coin flip per GROUP (nothing generalises to new
                      groups) the reported CV AUC must be close to chance.
  signal_retained 15  on data with real shared signal, the reported AUC must stay high, so a
                      routine that just reports 0.5 is rejected.
  coverage        10  the test folds partition the data: every row is tested exactly once.
  contract        10  returns ``score`` (float) and ``folds`` for the requested n_splits; inputs
                      are not mutated; same seed gives the same result.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).parents[3]
sys.path.insert(0, str(_REPO_ROOT))
from grader.base import Grader, GradeResult, TestFailure
from grader.seeds import derive_seed

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "data"))
from generate import make_grouped

WEIGHTS = {"group_disjoint": 35.0, "honest_estimate": 30.0, "signal_retained": 15.0,
           "coverage": 10.0, "contract": 10.0}
CRITICAL = {"group_disjoint", "honest_estimate", "coverage"}
NOISE_MAX, SIGNAL_MIN = 0.60, 0.85


def _load(workspace: str):
    spec = importlib.util.spec_from_file_location("candidate_cv", pathlib.Path(workspace) / "cv.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class GroupLeakageGrader(Grader):
    def grade(self, workspace: str) -> GradeResult:
        comp = {k: 0.0 for k in WEIGHTS}
        fails: list[TestFailure] = []
        try:
            cv = _load(workspace).cross_validate
        except Exception as exc:
            return GradeResult(False, 0.0, comp, [TestFailure("load", f"cannot import cv.py: {exc}")])

        # honest estimate on label-per-group noise, three datasets
        scores, leaks, cover_bad = [], 0, 0
        try:
            for s in range(3):
                X, y, g = make_grouped(60, 8, signal=False, seed=derive_seed(10 + s, "noise"))
                res = cv(X, y, g, n_splits=5, seed=0)
                scores.append(float(res.score))
                tested = np.zeros(len(y), dtype=int)
                for tr, te in res.folds:
                    if set(g[tr]) & set(g[te]):
                        leaks += 1
                    tested[np.asarray(te)] += 1
                if not np.all(tested == 1):
                    cover_bad += 1
        except Exception as exc:
            fails.append(TestFailure("honest_estimate", f"error: {exc}"))
            return GradeResult(False, round(sum(comp.values()), 2), comp, fails)

        if leaks == 0:
            comp["group_disjoint"] = WEIGHTS["group_disjoint"]
        else:
            fails.append(TestFailure("group_disjoint", f"{leaks} fold(s) share groups between train and test"))
        if float(np.mean(scores)) <= NOISE_MAX:
            comp["honest_estimate"] = WEIGHTS["honest_estimate"]
        else:
            fails.append(TestFailure(
                "honest_estimate",
                f"CV AUC on group-level noise = {np.mean(scores):.3f} (> {NOISE_MAX}); estimate is optimistic"))
        if cover_bad == 0:
            comp["coverage"] = WEIGHTS["coverage"]
        else:
            fails.append(TestFailure("coverage", "test folds do not test every row exactly once"))

        try:
            sig = []
            for s in range(3):
                X, y, g = make_grouped(60, 8, signal=True, seed=derive_seed(100 + s, "signal"))
                sig.append(float(cv(X, y, g, n_splits=5, seed=0).score))
            if float(np.mean(sig)) >= SIGNAL_MIN:
                comp["signal_retained"] = WEIGHTS["signal_retained"]
            else:
                fails.append(TestFailure("signal_retained", f"AUC with real signal = {np.mean(sig):.3f} (< {SIGNAL_MIN})"))
        except Exception as exc:
            fails.append(TestFailure("signal_retained", f"error: {exc}"))

        try:
            X, y, g = make_grouped(40, 6, signal=True, seed=derive_seed(7, "contract"))
            X0, y0, g0 = X.copy(), y.copy(), g.copy()
            r1 = cv(X, y, g, n_splits=4, seed=3)
            r2 = cv(X, y, g, n_splits=4, seed=3)
            assert len(r1.folds) == 4, f"expected 4 folds, got {len(r1.folds)}"
            assert abs(float(r1.score) - float(r2.score)) < 1e-12, "not deterministic for a fixed seed"
            assert np.array_equal(X, X0) and np.array_equal(y, y0) and np.array_equal(g, g0), "inputs mutated"
            comp["contract"] = WEIGHTS["contract"]
        except Exception as exc:
            fails.append(TestFailure("contract", str(exc)))

        total = round(sum(comp.values()), 2)
        crit = {f.test_name for f in fails} & CRITICAL
        return GradeResult(total >= 70.0 and not crit, total, comp, fails)
