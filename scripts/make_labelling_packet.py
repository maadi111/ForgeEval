"""Build a blind labelling packet of surviving mutants for an independent reviewer.

Samples N_UNEXPLAINED unexplained survivors and N_TRIAGED survivors that the author's rules labelled harmless
(equivalent / acceptable), hides every author label, and writes:
  <out>/packet.md   what the reviewer reads (task, code context, diff)
  <out>/labels.csv  what the reviewer fills in
and the answer key to the path given by --key (kept OUT of the repository so the reviewer stays blind).
"""

from __future__ import annotations

import argparse
import ast
import csv
import difflib
import json
import pathlib
import random

import yaml

from grader.loader import REPO_ROOT, find_benchmark_dir
from validation.mutate import enumerate_sites, identity, mutate

N_UNEXPLAINED, N_TRIAGED = 20, 10


def survivors() -> list[dict]:
    triage = json.loads((REPO_ROOT / "validation" / "triage.json").read_text())
    out = []
    for f in sorted((REPO_ROOT / "results" / "validation").glob("*-v1.json")):
        rec = json.loads(f.read_text())
        task = rec["task_id"]
        for r in rec["results"]:
            if r["kind"] != "mutant" or not r["passed"]:
                continue
            t = triage.get(task, {}).get(r["name"] + "|" + r["operator"])
            out.append({"task": task, "name": r["name"], "operator": r["operator"], "description": r["description"],
                        "line": r["line"], "author_label": t["label"] if t else "unexplained",
                        "author_reason": t["reason"] if t else ""})
    return out


def diff_for(item: dict) -> tuple[str, str, str]:
    bdir = find_benchmark_dir(item["task"])
    ref, rest = item["name"].split("/", 1)
    fname = rest.rsplit(":", 1)[0]
    path = pathlib.Path(bdir) / "reference" / ref / fname
    src = path.read_text()
    site = next(s for s in enumerate_sites(src)
                if s.operator == item["operator"] and s.lineno == item["line"] and s.description == item["description"])
    mutated = mutate(src, site)
    d = "\n".join(difflib.unified_diff(identity(src).splitlines(), mutated.splitlines(), "original", "mutant", lineterm="", n=2))
    lines = src.splitlines()
    ctx = "\n".join(f"{i + 1:4d}  {lines[i]}" for i in range(max(0, item["line"] - 9), min(len(lines), item["line"] + 8)))
    return f"{ref}/{fname}", ctx, d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, help="where to write the private answer key (outside the repo)")
    ap.add_argument("--out", required=True, help="directory for packet.md and labels.csv (outside the repo)")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    allv = survivors()
    unexp = [s for s in allv if s["author_label"] == "unexplained"]
    triaged = [s for s in allv if s["author_label"] != "unexplained"]
    pick = rng.sample(unexp, N_UNEXPLAINED) + rng.sample(triaged, N_TRIAGED)
    rng.shuffle(pick)
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    md, rows, key = [], [], {}
    for i, it in enumerate(pick, 1):
        lid = f"L{i:02d}"
        key[lid] = {k: it[k] for k in ("task", "name", "author_label", "author_reason")}
        meta = yaml.safe_load((pathlib.Path(find_benchmark_dir(it["task"])) / "task.yaml").read_text())
        file_, ctx, diff = diff_for(it)
        gsrc = (pathlib.Path(find_benchmark_dir(it["task"])) / "grader" / "grader.py").read_text()
        checks = (ast.get_docstring(ast.parse(gsrc)) or "(no description)").strip()[:1800]
        md.append(f"## {lid}  ·  task `{it['task']}`  ·  file `{file_}`  ·  line {it['line']}\n\n"
                  f"**Task:** {meta['title']}. {' '.join(str(meta['description']).split())}\n\n"
                  f"**What the grader checks (from its own header):**\n```text\n{checks}\n```\n\n"
                  f"**Code around the changed line (original, known-good solution):**\n```python\n{ctx}\n```\n\n"
                  f"**The change that the grader did NOT reject** (type: {it['description']}):\n```diff\n{diff}\n```\n")
        rows.append({"id": lid, "label": "", "confidence_1to3": "", "notes": ""})
    (out_dir / "packet.md").write_text("# Labelling packet\n\nRead the instructions document first.\n\n" + "\n---\n\n".join(md))
    with open(out_dir / "labels.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "label", "confidence_1to3", "notes"])
        w.writeheader()
        w.writerows(rows)
    pathlib.Path(a.key).write_text(json.dumps(key, indent=2))
    print(f"{len(pick)} items; key -> {a.key}")


if __name__ == "__main__":
    main()
