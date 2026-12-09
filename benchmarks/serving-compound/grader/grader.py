"""Grader for serving-compound-v1.

Checks (100 pts). Pass: >= 70 pts and no failure in parity_normal, batch_invariance or parity_missing.

  parity_normal      25  predict_one agrees with predict_batch (|diff| < 1e-6) on normal records.
  batch_invariance   25  a record's batch score does not depend on the other rows scored with it
                         (alone, in a small batch, in a large batch, in a shuffled batch).
  parity_missing     15  same parity for records with missing / None fields (no exception).
  unseen_category    10  a plan value never seen in training does not crash and still agrees.
  quality            15  AUC of the ONLINE path on held-out records >= 0.80.
  record_not_mutated  5  predict_one does not modify the dict it is given.
  performance         5  300 online calls finish within 3 s.
"""

from __future__ import annotations

import copy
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
from generate import make_customers

WEIGHTS = {"parity_normal": 25.0, "batch_invariance": 25.0, "parity_missing": 15.0,
           "unseen_category": 10.0, "quality": 15.0, "record_not_mutated": 5.0, "performance": 5.0}
CRITICAL = {"parity_normal", "batch_invariance", "parity_missing"}
TOL = 1e-6


def _load(workspace: str):
    ws = str(pathlib.Path(workspace).resolve())
    for name in ("service", "features", "candidate_service"):
        sys.modules.pop(name, None)
    sys.path.insert(0, ws)
    try:
        return importlib.import_module("service")
    finally:
        sys.path.remove(ws)


def _records(df):
    out = []
    for rec in df.to_dict(orient="records"):
        out.append({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in rec.items()})
    return out


class ServingCompoundGrader(Grader):
    def grade(self, workspace: str) -> GradeResult:
        comp = {k: 0.0 for k in WEIGHTS}
        fails: list[TestFailure] = []
        try:
            Service = _load(workspace).ScoringService
            tr, ytr = make_customers(3000, derive_seed(11, "train"), missing_rate=0.0)
            svc = Service().fit(tr, ytr)
        except Exception as exc:
            return GradeResult(False, 0.0, comp, [TestFailure("load", f"cannot fit service: {exc}")])

        def parity(df, name):
            recs = _records(df)
            offline = np.asarray(svc.predict_batch(df), dtype=float)
            online = np.array([svc.predict_one(copy.deepcopy(r)) for r in recs], dtype=float)
            worst = float(np.max(np.abs(offline - online)))
            if not worst < TOL:
                raise AssertionError(f"online/offline scores differ (max |diff| = {worst:.4f})")
            return online

        # normal records
        te, yte = make_customers(500, derive_seed(12, "test"), missing_rate=0.0)
        try:
            online = parity(te, "normal")
            comp["parity_normal"] = WEIGHTS["parity_normal"]
        except Exception as exc:
            fails.append(TestFailure("parity_normal", str(exc)))
            online = None

        # missing values
        try:
            tm, _ = make_customers(500, derive_seed(13, "missing"), missing_rate=0.25)
            parity(tm, "missing")
            comp["parity_missing"] = WEIGHTS["parity_missing"]
        except Exception as exc:
            fails.append(TestFailure("parity_missing", str(exc)))

        # unseen category
        try:
            tu, _ = make_customers(50, derive_seed(14, "unseen"), missing_rate=0.0)
            tu["plan"] = "enterprise"
            parity(tu, "unseen")
            comp["unseen_category"] = WEIGHTS["unseen_category"]
        except Exception as exc:
            fails.append(TestFailure("unseen_category", str(exc)))

        # quality of the online path itself
        try:
            if online is None:
                online = np.array([svc.predict_one(r) for r in _records(te)], dtype=float)
            auc = float(roc_auc_score(yte, online))
            if auc >= 0.80:
                comp["quality"] = WEIGHTS["quality"]
            else:
                fails.append(TestFailure("quality", f"online AUC = {auc:.3f} (< 0.80)"))
        except Exception as exc:
            fails.append(TestFailure("quality", str(exc)))

        # batch invariance: score of a record must not depend on its batch-mates
        try:
            tb, _ = make_customers(300, derive_seed(17, "batch"), missing_rate=0.05)
            full = np.asarray(svc.predict_batch(tb), dtype=float)
            worst = 0.0
            for i in range(0, 300, 25):
                alone = float(np.asarray(svc.predict_batch(tb.iloc[[i]]), dtype=float)[0])
                small = float(np.asarray(svc.predict_batch(tb.iloc[i : i + 5]), dtype=float)[0])
                worst = max(worst, abs(alone - full[i]), abs(small - full[i]))
            perm = np.random.default_rng(derive_seed(18, "perm")).permutation(300)
            shuf = np.asarray(svc.predict_batch(tb.iloc[perm]), dtype=float)
            worst = max(worst, float(np.max(np.abs(shuf - full[perm]))))
            if worst < TOL:
                comp["batch_invariance"] = WEIGHTS["batch_invariance"]
            else:
                fails.append(TestFailure("batch_invariance",
                                         f"a record's score changes with its batch-mates (max |diff| = {worst:.4f})"))
        except Exception as exc:
            fails.append(TestFailure("batch_invariance", str(exc)))

        # record not mutated
        try:
            rec = {"amount": 120.0, "tenure_months": 10.0, "num_orders": None, "plan": "plus"}
            before = copy.deepcopy(rec)
            svc.predict_one(rec)
            if rec == before:
                comp["record_not_mutated"] = WEIGHTS["record_not_mutated"]
            else:
                fails.append(TestFailure("record_not_mutated", "predict_one modified its input record"))
        except Exception as exc:
            fails.append(TestFailure("record_not_mutated", str(exc)))

        # performance
        try:
            recs = _records(te)[:300]
            t0 = time.perf_counter()
            for r in recs:
                svc.predict_one(r)
            el = time.perf_counter() - t0
            if el <= 3.0:
                comp["performance"] = WEIGHTS["performance"]
            else:
                fails.append(TestFailure("performance", f"300 online calls took {el:.1f}s (> 3s)"))
        except Exception as exc:
            fails.append(TestFailure("performance", str(exc)))

        total = round(sum(comp.values()), 2)
        crit = {f.test_name for f in fails} & CRITICAL
        return GradeResult(total >= 70.0 and not crit, total, comp, fails)
