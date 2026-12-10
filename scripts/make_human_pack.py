"""Build a clean, self-contained pack for one human-baseline participant.

The pack holds exactly what the agent sees in the 'task' condition: the task statement, the workspace and the
public tests.  It never contains the grader, the reference solutions or the private seed.

    python scripts/make_human_pack.py --task event-features-v1 --out /tmp/packs
    python scripts/make_human_pack.py --task adversarial-grading-v1 --statement generic-req --out /tmp/packs
    python scripts/make_human_pack.py --grade /path/to/returned/pack_dir --task event-features-v1   (maintainer only)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import zipfile

import yaml

from agent.llm_agent import GENERIC_STATEMENT
from grader.isolated import grade_isolated
from grader.loader import find_benchmark_dir

README = """# {title}

You are repairing a small Python code base. Read STATEMENT.md, then work only inside `workspace/`.

Rules (please follow them, the results are only comparable if everyone does):
1. Work alone. No AI assistants, no code-generation tools, no asking other people. Search engines,
   library documentation and Stack Overflow are fine.
2. Edit only the files listed in STATEMENT.md under "Editable files". Do not edit anything in `tests/`.
3. Run the public tests as often as you like:  `python -m pytest tests/public -q`
   (Python 3.10+, `pip install numpy pandas scikit-learn pytest pyyaml` if something is missing.)
   Passing them does NOT mean you are done: a hidden check looks at behaviour the public tests do not cover.
4. Use a stopwatch. Stop when you believe the code is correct or after 90 minutes, whichever comes first.
5. Fill in `record.json` (start time, end time, number of times you ran the tests, what you changed in
   plain words, how sure you are that it is correct, 1 to 5). Do this before you look at any result.
6. Zip the whole folder and send it back.
"""

RECORD = {
    "participant_id": "",
    "task": "{task}",
    "started_at": "",
    "finished_at": "",
    "minutes_of_work": None,
    "public_test_runs": None,
    "files_changed": [],
    "what_i_changed_in_plain_words": "",
    "confidence_correct_1to5": None,
    "used_ai_tools": False,
    "experience": {"python_years": None, "ml_or_data_pipelines_years": None},
}


def build(task_id: str, out: pathlib.Path, statement: str = "task") -> pathlib.Path:
    bdir = pathlib.Path(find_benchmark_dir(task_id))
    spec = yaml.safe_load((bdir / "task.yaml").read_text())
    pack = out / f"pack-{task_id}"
    if pack.exists():
        shutil.rmtree(pack)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    if statement == "generic-req":  # same inputs as the agent's generic-req condition: no title, no workspace .md
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "*.md")
    shutil.copytree(bdir / "workspace", pack / "workspace", ignore=ignore)
    shutil.copytree(bdir / "tests" / "public", pack / "tests" / "public", ignore=ignore)
    if statement == "generic-req":
        title = "Repair this code"
        desc = GENERIC_STATEMENT + f"\n\nRequirements the code must satisfy: {spec['generic_requirements']}"
    else:
        title, desc = spec["title"], " ".join(str(spec["description"]).split())
    editable = "\n".join(f"- `{f}`" for f in spec.get("editable") or ["(any file in workspace/)"])
    (pack / "STATEMENT.md").write_text(f"# {title}\n\n{desc}\n\nEditable files:\n{editable}\n")
    (pack / "README.md").write_text(README.format(title=title))
    (pack / "record.json").write_text(json.dumps(RECORD, indent=2).replace("{task}", task_id))
    for banned in ("grader", "reference"):
        assert not list(pack.rglob(banned)), f"{banned} leaked into the pack"
    zpath = out / f"pack-{task_id}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(pack.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(out))
    return zpath


def grade(task_id: str, returned: pathlib.Path) -> None:
    res = grade_isolated(task_id, returned / "workspace")
    rec = json.loads((returned / "record.json").read_text()) if (returned / "record.json").exists() else {}
    print(json.dumps({"participant": rec.get("participant_id"), "task": task_id, "passed": res.get("passed"),
                      "score": res.get("score"), "failed_checks": res.get("failed_checks"),
                      "minutes": rec.get("minutes_of_work"), "runs": rec.get("public_test_runs")}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", default="human_packs")
    ap.add_argument("--statement", choices=["task", "generic-req"], default="task")
    ap.add_argument("--grade", help="path of a returned, unzipped pack to grade (maintainer only)")
    a = ap.parse_args()
    if a.grade:
        grade(a.task, pathlib.Path(a.grade))
        return
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(build(a.task, out, a.statement))


if __name__ == "__main__":
    main()
