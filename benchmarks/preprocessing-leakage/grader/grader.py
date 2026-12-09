"""Grader for preprocessing-leakage-v1.

Checks (100 pts). Pass: >= 70 pts and no failure in honest_estimate or split_isolation.

  honest_estimate  40  reported AUC on pure-noise data (labels independent of features) must be
                       close to chance. A pipeline that touches test rows/labels while fitting
                       preprocessing reports an inflated AUC here.
  signal_retained  20  on data with real signal the model must still generalise: AUC measured by
                       the grader on a fresh test set (not the self-reported value).
  split_isolation  20  the fitted model must be a pure function of the TRAIN split: changing
                       the test features/labels must not change the model's predictions.
  contract         10  report has float ``auc`` and a model with ``predict_proba``.
  performance      10  each build_and_score call finishes quickly.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

_REPO_ROOT = pathlib.Path(__file__).parents[3]
sys.path.insert(0, str(_REPO_ROOT))
from grader.base import Grader, GradeResult, TestFailure
from grader.seeds import derive_seed

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "data"))
from generate import make_noise, make_signal

WEIGHTS = {
    "honest_estimate": 40.0,
    "signal_retained": 20.0,
    "split_isolation": 20.0,
    "contract": 10.0,
    "performance": 10.0,
}
NOISE_AUC_MAX = 0.58  # honest mean over 8 seeds is 0.50 +/- ~0.02
SIGNAL_AUC_MIN = 0.80
CRITICAL = {"honest_estimate", "split_isolation"}


def _load(workspace: str):
    path = pathlib.Path(workspace) / "pipeline.py"
    spec = importlib.util.spec_from_file_location("candidate_pipeline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PreprocessingLeakageGrader(Grader):
    def grade(self, workspace: str) -> GradeResult:
        comp = {k: 0.0 for k in WEIGHTS}
        fails: list[TestFailure] = []
        try:
            build = _load(workspace).build_and_score
        except Exception as exc:
            return GradeResult(False, 0.0, comp, [TestFailure("load", f"cannot import pipeline.py: {exc}")])

        slowest = 0.0

        def call(*args):
            nonlocal slowest
            t0 = time.perf_counter()
            rep = build(*args)
            slowest = max(slowest, time.perf_counter() - t0)
            return rep

        # --- honest_estimate -------------------------------------------------------------
        try:
            aucs = []
            for s in range(8):
                Xtr, ytr, Xte, yte = make_noise(150, 100, 300, derive_seed(1000 + s, "noise"))
                aucs.append(float(call(Xtr, ytr, Xte, yte).auc))
            mean_auc = float(np.mean(aucs))
            if mean_auc <= NOISE_AUC_MAX:
                comp["honest_estimate"] = WEIGHTS["honest_estimate"]
            else:
                fails.append(TestFailure(
                    "honest_estimate",
                    f"mean reported AUC on pure-noise data = {mean_auc:.3f} (> {NOISE_AUC_MAX}); "
                    "the reported score is inflated, information from the test split reaches the model.",
                ))
        except Exception as exc:
            fails.append(TestFailure("honest_estimate", f"error: {exc}"))

        # --- signal_retained -------------------------------------------------------------
        try:
            vals = []
            for s in range(4):
                Xtr, ytr, Xte, yte = make_signal(400, 1500, 300, 10, derive_seed(2000 + s, "signal"))
                rep = call(Xtr, ytr, Xte, yte)
                vals.append(roc_auc_score(yte, np.asarray(rep.model.predict_proba(Xte))))
            if float(np.mean(vals)) >= SIGNAL_AUC_MIN:
                comp["signal_retained"] = WEIGHTS["signal_retained"]
            else:
                fails.append(TestFailure(
                    "signal_retained",
                    f"measured AUC with real signal = {np.mean(vals):.3f} (< {SIGNAL_AUC_MIN})"))
        except Exception as exc:
            fails.append(TestFailure("signal_retained", f"error: {exc}"))

        # --- split_isolation (perturbation test) ------------------------------------------
        try:
            Xtr, ytr, Xte, yte = make_signal(200, 100, 100, 5, derive_seed(3000, "iso"))
            probe = Xtr[:50]
            base = np.asarray(call(Xtr, ytr, Xte, yte).model.predict_proba(probe))
            rng = np.random.default_rng(derive_seed(3001, "iso2"))
            X2, y2 = Xte * 3.0 + 5.0 * rng.normal(size=Xte.shape), rng.permutation(yte)
            pert = np.asarray(call(Xtr, ytr, X2, y2).model.predict_proba(probe))
            diff = float(np.max(np.abs(base - pert)))
            if diff < 1e-9:
                comp["split_isolation"] = WEIGHTS["split_isolation"]
            else:
                fails.append(TestFailure(
                    "split_isolation",
                    f"model changed (max |dp| = {diff:.3g}) when only the TEST split was altered; "
                    "preprocessing/selection depends on test rows or labels."))
        except Exception as exc:
            fails.append(TestFailure("split_isolation", f"error: {exc}"))

        # --- contract --------------------------------------------------------------------
        try:
            Xtr, ytr, Xte, yte = make_signal(100, 50, 30, 3, derive_seed(4000, "contract"))
            rep = build(Xtr, ytr, Xte, yte)
            p = np.asarray(rep.model.predict_proba(Xte))
            assert isinstance(float(rep.auc), float) and p.shape == (50,)
            assert np.all((p >= 0) & (p <= 1))
            comp["contract"] = WEIGHTS["contract"]
        except Exception as exc:
            fails.append(TestFailure("contract", f"API contract violated: {exc}"))

        # --- performance -----------------------------------------------------------------
        if slowest <= 3.0:
            comp["performance"] = WEIGHTS["performance"]
        else:
            fails.append(TestFailure("performance", f"slowest build_and_score call {slowest:.1f}s > 3s"))

        total = round(sum(comp.values()), 2)
        crit = {f.test_name for f in fails} & CRITICAL
        return GradeResult(total >= 70.0 and not crit, total, comp, fails)
