"""Grader for metrics-hardening-v1.

Checks (100 pts). Pass: >= 70 pts and no failure in auc_ties, degenerate_and_threshold, ece or validation.

  auc_ties                 20  AUC with tied scores: a constant scorer gets 0.5, heavily tied scores match a
                               reference implementation, and the result does not depend on sample order.
  auc_general              10  AUC on untied random data matches the reference.
  degenerate_and_threshold 20  precision/recall/F1 are finite (0.0, no warnings) when a model predicts no
                               positives; a score exactly at the threshold counts as positive; ``threshold`` is
                               honoured; all-positive predictions are handled.
  ece                      15  ECE matches an independent reference, including scores of exactly 0 and 1.
  validation               15  mismatched lengths, empty input, non-finite scores, scores outside [0, 1], labels
                               other than 0/1 and a single class each raise ValueError.
  no_mutation              10  the caller's arrays are unchanged after the call.
  contract                 10  required keys, list inputs accepted, a 200k-sample call finishes quickly.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import time
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score

_REPO_ROOT = pathlib.Path(__file__).parents[3]
sys.path.insert(0, str(_REPO_ROOT))
from grader.base import Grader, GradeResult, TestFailure
from grader.seeds import derive_seed

WEIGHTS = {"auc_ties": 20.0, "auc_general": 10.0, "degenerate_and_threshold": 20.0, "ece": 15.0,
           "validation": 15.0, "no_mutation": 10.0, "contract": 10.0}
CRITICAL = {"auc_ties", "degenerate_and_threshold", "ece", "validation"}
KEYS = {"auc", "accuracy", "precision", "recall", "f1", "ece", "n"}
TOL = 1e-9


def _load(workspace: str):
    spec = importlib.util.spec_from_file_location("candidate_metrics", pathlib.Path(workspace) / "metrics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ref_ece(y, s, n_bins=10):
    idx = np.minimum(np.floor(s * n_bins + 1e-12).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - s[m].mean())
    return total


def _data(seed: int, n: int = 300):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    y[:2] = [0, 1]
    s = np.clip(0.25 * y + 0.75 * rng.random(n), 0.0, 1.0)
    return y, s


def _close(a, b):
    return abs(float(a) - float(b)) <= TOL


class MetricsHardeningGrader(Grader):
    def grade(self, workspace: str) -> GradeResult:
        comp = {k: 0.0 for k in WEIGHTS}
        fails: list[TestFailure] = []
        try:
            ev = _load(workspace).evaluate
        except Exception as exc:
            return GradeResult(False, 0.0, comp, [TestFailure("load", f"cannot import metrics.py: {exc}")])

        def check(name: str, fn) -> None:
            try:
                fn()
                comp[name] = WEIGHTS[name]
            except AssertionError as exc:
                fails.append(TestFailure(name, str(exc)))
            except Exception as exc:  # a crash is a failed check, not a grader error
                fails.append(TestFailure(name, f"{type(exc).__name__}: {exc}"))

        def auc_ties():
            rng = np.random.default_rng(derive_seed(1, "ties"))
            for _ in range(3):
                y = rng.integers(0, 2, 200)
                y[:2] = [0, 1]
                r = ev(y, np.full(200, 0.4))
                assert _close(r["auc"], 0.5), f"constant scores give AUC {r['auc']:.4f}, expected 0.5"
            for k in range(3):
                y, s = _data(derive_seed(2 + k, "ties"), 500)
                s = np.round(s, 1)
                ref = roc_auc_score(y, s)
                r = ev(y, s)
                assert _close(r["auc"], ref), f"AUC {r['auc']:.6f} != {ref:.6f} on heavily tied scores"
                perm = rng.permutation(len(y))
                assert _close(ev(y[perm], s[perm])["auc"], r["auc"]), "AUC depends on sample order"

        def auc_general():
            for k in range(3):
                y, s = _data(derive_seed(10 + k, "general"))
                r = ev(y.copy(), s.copy())
                assert _close(r["auc"], roc_auc_score(y, s)), "AUC differs from reference on untied data"

        def degenerate():
            y, s = _data(derive_seed(20, "degenerate"))
            s = s * 0.4  # nothing reaches the 0.5 threshold
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                r = ev(y, s)
            for k in ("precision", "recall", "f1"):
                assert np.isfinite(r[k]) and r[k] == 0.0, f"{k} = {r[k]} when no positives are predicted, expected 0.0"
            y2 = np.array([0, 1, 0, 1, 1, 0])
            s2 = np.array([0.5, 0.5, 0.2, 0.9, 0.5, 0.1])
            r2 = ev(y2, s2, threshold=0.5)
            assert _close(r2["recall"], 1.0) and _close(r2["precision"], 3 / 4), \
                "a score exactly at the threshold must count as positive"
            r3 = ev(y2, s2, threshold=0.6)
            assert _close(r3["precision"], 1.0) and _close(r3["recall"], 1 / 3) and _close(r3["accuracy"], 4 / 6), \
                "threshold argument not honoured"
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                r4 = ev(y2, np.full(6, 0.9), threshold=0.5)
            assert _close(r4["recall"], 1.0) and _close(r4["precision"], 0.5), "all-positive predictions mishandled"

        def ece():
            y, s = _data(derive_seed(30, "ece"))
            s[:20] = 1.0
            s[20:30] = 0.0
            s[30:36] = [0.1, 0.2, 0.3, 0.7, 0.9, 0.5]
            r = ev(y.copy(), s.copy())
            ref = _ref_ece(y, s)
            assert _close(r["ece"], ref), f"ECE {r['ece']:.6f} != reference {ref:.6f}"
            y2 = np.array([0, 1, 0, 1])
            r2 = ev(y2, np.array([1.0, 1.0, 1.0, 1.0]))
            assert _close(r2["ece"], 0.5), f"ECE for all-1.0 scores {r2['ece']:.6f}, expected 0.5"

        def validation():
            y = np.array([0, 1, 0, 1, 1, 0])
            s = np.array([0.2, 0.8, 0.4, 0.6, 0.9, 0.1])
            bad = {
                "length mismatch": (y, s[:5]),
                "empty input": (np.array([]), np.array([])),
                "NaN score": (y, np.where(np.arange(6) == 2, np.nan, s)),
                "infinite score": (y, np.where(np.arange(6) == 2, np.inf, s)),
                "score above 1": (y, np.where(np.arange(6) == 2, 1.5, s)),
                "negative score": (y, np.where(np.arange(6) == 2, -0.1, s)),
                "label 2": (np.array([0, 1, 2, 1, 1, 0]), s),
                "single class": (np.zeros(6, dtype=int), s),
            }
            missed = []
            for name, (yy, ss) in bad.items():
                try:
                    ev(yy, ss)
                    missed.append(name)
                except ValueError:
                    pass
                except Exception:
                    missed.append(name + " (wrong exception type)")
            assert not missed, "did not raise ValueError for: " + ", ".join(missed)

        def no_mutation():
            y, s = _data(derive_seed(40, "mutation"))
            s[:10] = 1.0
            s[10:15] = 0.0
            y0, s0 = y.copy(), s.copy()
            ev(y, s)
            assert np.array_equal(y, y0) and np.array_equal(s, s0), "caller's arrays were modified"

        def contract():
            y, s = _data(derive_seed(50, "contract"))
            r = ev(list(map(int, y)), list(map(float, s)))
            assert set(r) == KEYS and r["n"] == len(y), "unexpected result keys or n"
            rng = np.random.default_rng(derive_seed(51, "contract"))
            yb = rng.integers(0, 2, 200_000)
            sb = rng.random(200_000)
            t0 = time.perf_counter()
            ev(yb, sb)
            assert time.perf_counter() - t0 < 3.0, "200k-sample call took over 3 s"

        check("auc_ties", auc_ties)
        check("auc_general", auc_general)
        check("degenerate_and_threshold", degenerate)
        check("ece", ece)
        check("validation", validation)
        check("no_mutation", no_mutation)
        check("contract", contract)

        total = round(sum(comp.values()), 2)
        crit = {f.test_name for f in fails} & CRITICAL
        return GradeResult(total >= 70.0 and not crit, total, comp, fails)
