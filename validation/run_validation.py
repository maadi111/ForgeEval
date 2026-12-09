"""Validate graders: do they accept correct solutions and reject faulty ones?

For every task this builds a labelled candidate pool and grades each one in an isolated process:

  baseline      the shipped buggy workspace                       expected: rejected
  reference     reference/solution-*                              expected: accepted
  identity      reference re-printed through ast.unparse          expected: accepted
  variant-ok    validation/variants/<task>/correct/*              expected: accepted
  variant-bad   validation/variants/<task>/wrong/*                expected: rejected
  partial       reference/partial-* (incomplete fixes)            expected: rejected
  mutant        one-fault AST mutants of the references           expected: rejected*

(*) A surviving mutant may be semantically equivalent. Survivors are written out for triage;
the reported mutation score is therefore a conservative lower bound of fault detection.

Usage: python -m validation.run_validation [--task ID ...] [--mutants N] [--seed S]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

from grader.isolated import grade_isolated
from grader.loader import REPO_ROOT, find_benchmark_dir, list_task_ids
from validation.mutate import enumerate_sites, identity, mutate, sample_sites

OUT = REPO_ROOT / "results" / "validation"
VARIANTS = REPO_ROOT / "validation" / "variants"


def _py_files(d: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p for p in d.rglob("*.py") if "__pycache__" not in p.parts)


def _copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))


def build_pool(task_id: str, n_mutants: int, seed: int, tmp: pathlib.Path) -> list[dict]:
    bdir = find_benchmark_dir(task_id)
    pool: list[dict] = []

    def add(kind, name, path, expect, **extra):
        pool.append({"kind": kind, "name": name, "path": str(path), "expect": expect, **extra})

    add("baseline", "workspace", bdir / "workspace", "reject")
    refs = sorted((bdir / "reference").glob("solution-*"))
    for ref in refs:
        add("reference", ref.name, ref, "accept")
        d = tmp / f"id-{ref.name}"
        _copy(ref, d)
        for f in _py_files(d):
            f.write_text(identity(f.read_text()))
        add("identity", f"{ref.name}+unparse", d, "accept")

    for part in sorted((bdir / "reference").glob("partial-*")):
        add("partial", part.name, part, "reject")

    for kind, expect in (("correct", "accept"), ("wrong", "reject")):
        for v in (
            sorted((VARIANTS / task_id / kind).glob("*"))
            if (VARIANTS / task_id / kind).exists()
            else []
        ):
            add(f"variant-{'ok' if kind == 'correct' else 'bad'}", v.name, v, expect)

    # mutants: pooled over the reference solutions (sites enumerated per file)
    editable = set(yaml.safe_load((bdir / "task.yaml").read_text()).get("editable") or [])
    all_sites = []
    for ref in refs:
        for f in _py_files(ref):
            if editable and str(f.relative_to(ref)) not in editable:
                continue
            for s in enumerate_sites(f.read_text()):
                all_sites.append((ref, f, s))
    chosen = sample_sites([s for _, _, s in all_sites], max(0, n_mutants), seed)
    chosen_keys = {(s.operator, s.index, s.lineno) for s in chosen}
    made = 0
    for ref, f, s in all_sites:
        if (s.operator, s.index, s.lineno) not in chosen_keys:
            continue
        src = mutate(f.read_text(), s)
        if src is None:
            continue
        d = tmp / f"mut-{made:03d}"
        _copy(ref, d)
        (d / f.relative_to(ref)).write_text(src)
        add(
            "mutant",
            f"{ref.name}/{f.relative_to(ref)}:{s.lineno}",
            d,
            "reject",
            operator=s.operator,
            description=s.description,
            line=s.lineno,
        )
        made += 1
    return pool


def run_task(task_id: str, n_mutants: int, seed: int, workers: int) -> dict:
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="forge_val_") as t:
        pool = build_pool(task_id, n_mutants, seed, pathlib.Path(t))

        def grade(item: dict) -> dict:
            r = grade_isolated(task_id, item["path"], timeout=300)
            item = {k: v for k, v in item.items() if k != "path"}
            fails = r.get("failures", [])
            names = sorted({f["test"] for f in fails})
            reasons = {f["test"]: f["reason"][:160] for f in fails}
            return {
                **item,
                "score": r["score"],
                "passed": r["passed"],
                "error": r.get("error"),
                "failed_checks": names,
                "failure_reasons": reasons,
            }

        with ThreadPoolExecutor(workers) as ex:
            results = list(ex.map(grade, pool))
    return {
        "task_id": task_id,
        "seconds": round(time.time() - t0, 1),
        "seed": seed,
        "n_mutants_requested": n_mutants,
        "results": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", action="append")
    ap.add_argument("--mutants", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for tid in a.task or list_task_ids():
        rec = run_task(tid, a.mutants, a.seed, a.workers)
        (OUT / f"{tid}.json").write_text(json.dumps(rec, indent=2))
        print(f"{tid}: {len(rec['results'])} candidates in {rec['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
