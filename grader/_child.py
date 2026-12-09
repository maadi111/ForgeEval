"""Child-process entry point: grade one workspace and print a JSON result on the last line."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import warnings

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
warnings.filterwarnings("ignore")

from grader.loader import find_benchmark_dir, load_grader


def main() -> None:
    task_id, workspace = sys.argv[1], sys.argv[2]
    grader = load_grader(find_benchmark_dir(task_id))
    res = grader.grade(str(pathlib.Path(workspace).resolve()))
    out = {
        "task_id": task_id,
        "passed": bool(res.passed),
        "score": float(res.score),
        "components": {k: float(v) for k, v in res.components.items()},
        "failures": [{"test": f.test_name, "reason": f.reason} for f in res.failures],
    }
    sys.stdout.write("\n@@FORGEEVAL_RESULT@@" + json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
