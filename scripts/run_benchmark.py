"""CLI runner for evaluating candidate workspaces against ForgeEval benchmarks."""

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from grader.base import GradeResult
from grader.loader import find_benchmark_dir, load_grader


def print_report(task_id: str, workspace: str, result: GradeResult) -> None:
    print("=" * 60)
    print(f" ForgeEval Evaluation Report: {task_id}")
    print("=" * 60)
    print(f"Workspace: {workspace}")
    print(f"Status:    {'PASSED [OK]' if result.passed else 'FAILED [X]'}")
    print(f"Score:     {result.score:.1f} / 100.0")
    print("-" * 60)
    print("Component Breakdown:")
    for comp, score in result.components.items():
        print(f"  * {comp:<16} : {score:5.1f} pts")
    print("-" * 60)
    if result.failures:
        print("Failures & Warnings:")
        for fail in result.failures:
            print(f"  [!] [{fail.test_name}] {fail.reason}")
    else:
        print("No test failures detected.")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="ForgeEval Benchmark Runner")
    parser.add_argument("--task", required=True, help="Task ID (e.g., feature-leakage-v1)")
    parser.add_argument("--workspace", required=True, help="Path to workspace directory")
    parser.add_argument(
        "--json", action="store_true", help="Output raw JSON instead of text report"
    )
    args = parser.parse_args()

    bench_dir = find_benchmark_dir(args.task)
    grader = load_grader(bench_dir)
    result = grader.grade(str(pathlib.Path(args.workspace).resolve()))

    if args.json:
        report = {
            "task_id": args.task,
            "workspace": args.workspace,
            "passed": result.passed,
            "score": result.score,
            "components": result.components,
            "failures": [{"test": f.test_name, "reason": f.reason} for f in result.failures],
        }
        print(json.dumps(report, indent=2))
    else:
        print_report(args.task, args.workspace, result)

    sys.exit(0 if result.passed else 1)


if __name__ == "__main__":
    main()
