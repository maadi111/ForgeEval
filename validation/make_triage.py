"""Label surviving mutants by reading the mutated source line.

Only classes whose reason can be stated from the line itself are labelled.  Anything else stays
unlabelled and is reported as an unexplained survivor (a potential grader gap).  This is the
author's own triage, not an independent review; every label carries its reason.
"""

from __future__ import annotations

import json
import pathlib

from grader.loader import REPO_ROOT, find_benchmark_dir

OUT = REPO_ROOT / "results" / "validation"

HYPER = ("random_state", "n_estimators", "max_iter", "ngram_range", "sublinear_tf", "K_FEATURES", "default_rng", "rng.shuffle")
RULES = [
    (lambda d, s: "round(" in s and d.startswith("constant"), "equivalent",
     "rounding precision beyond the 1e-4 tolerance the contract allows"),
    (lambda d, s: ">= 0.5" in s and d == "comparison operator", "equivalent",
     "differs only when a probability is exactly 0.5 (measure zero for continuous scores)"),
    (lambda d, s: any(h in s for h in HYPER), "acceptable-alternative",
     "hyper-parameter / seed / shuffle order that the task contract does not fix"),
    (lambda d, s: s.startswith("def ") and d.startswith("constant"), "acceptable-alternative",
     "default argument value; graders always pass the argument explicitly"),
    (lambda d, s: ("corpus_path" in s or "model_path" in s) and (d == "Div swapped" or "Path" in d),
     "equivalent", "default-path construction is never executed: graders pass the path explicitly"),
    (lambda d, s: "deepcopy" in d, "equivalent",
     "defensive copy is redundant: the SHA-256 fixture verifier still detects in-place tampering"),
    (lambda d, s: "tamper_detected: bool = False" in s, "equivalent",
     "dataclass default is always overridden on graded paths"),
    (lambda d, s: "passed = (len(failures) == 0) and" in s and d == "and/or swapped", "equivalent",
     "when failures exist the score is capped at 60 < 80, so 'or' gives the same verdict"),
    (lambda d, s: "invariance_verified=" in s, "equivalent",
     "informational flag, not used for the pass/fail verdict"),
    (lambda d, s: "score=0.0" in s and d.startswith("constant"), "equivalent",
     "score on an early-error report path where passed=False already fixes the verdict"),
    (lambda d, s: "passed=False" in s and d.startswith("False"), "equivalent",
     "flag overwritten before the report is returned on graded paths"),
    (lambda d, s: ".sort(" in d and "key=" in s, "acceptable-alternative",
     "length-sorting is only a throughput optimisation; correctness does not depend on it"),
    (lambda d, s: "plan" in s and "== p" in s and d == "comparison operator", "acceptable-alternative",
     "inverted one-hot is an equivalent linear re-parametrisation and is applied identically online and offline"),
    (lambda d, s: "self.model = None" in s and "Assign deleted" in d, "equivalent",
     "attribute initialised to None and always assigned in fit() before use"),
    (lambda d, s: ".copy()" in s and ".astype(float)" in s, "equivalent",
     "astype(float) already returns a new frame; the extra copy() is redundant"),
    (lambda d, s: "plan" in s and ".astype(float)" in s and ".astype" in d, "equivalent",
     "bool one-hot columns are coerced to float by the following hstack/stack"),
    (lambda d, s: ("- pd.Series" in s) and d in {"Div swapped", "Sub swapped"}, "acceptable-alternative",
     "any deterministic scaling applied identically online and offline preserves parity; quality gates still pass"),
    (lambda d, s: "np.log1p(num[" in s and "Assign deleted" in d, "acceptable-alternative",
     "dropping the log transform consistently online and offline keeps parity; quality gates still pass"),
    (lambda d, s: "q_norm == 0" in s or (s == "return [" and d == "Return deleted"), "equivalent",
     ("zero-query guard is redundant: the general path also yields all-zero scores for a zero query vector "
      "(checked: the all-OOV probe passes with the guard mutated)")),
    (lambda d, s: "np.asarray" in s and d == "Assign deleted", "acceptable-alternative",
     "input coercion; inputs already arrays on graded paths"),
]


def main() -> None:
    triage: dict[str, dict] = {}
    for f in sorted(OUT.glob("*-v*.json")):
        rec = json.loads(f.read_text())
        task = rec["task_id"]
        bdir = find_benchmark_dir(task)
        for r in rec["results"]:
            if r["kind"] != "mutant" or not r["passed"]:
                continue
            ref, rest = r["name"].split("/", 1)
            fname, ln = rest.rsplit(":", 1)
            src = (pathlib.Path(bdir) / "reference" / ref / fname).read_text().splitlines()[int(ln) - 1].strip()
            if task == "event-features-v1" and ref == "solution-b" and fname != "pipeline.py":
                triage.setdefault(task, {})[r["name"] + "|" + r["operator"]] = {
                    "label": "equivalent",
                    "reason": "this reference computes everything in pipeline.py and never imports this module",
                }
                continue
            if task == "evaluation-compound-v1" and ref == "solution-b" and fname == "preprocessing.py":
                triage.setdefault(task, {})[r["name"] + "|" + r["operator"]] = {
                    "label": "equivalent",
                    "reason": "this reference never imports preprocessing.py (it fits a Pipeline inside evaluate.py)",
                }
                continue
            for test, label, why in RULES:
                if test(r["description"], src):
                    triage.setdefault(task, {})[r["name"] + "|" + r["operator"]] = {"label": label, "reason": why}
                    break
    (REPO_ROOT / "validation" / "triage.json").write_text(json.dumps(triage, indent=2, sort_keys=True))
    print({k: len(v) for k, v in triage.items()})


if __name__ == "__main__":
    main()
