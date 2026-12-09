"""Locate benchmarks and load their graders (shared by the CLI, harness and validation)."""

from __future__ import annotations

import importlib.util
import inspect
import pathlib
import sys

import yaml

from grader.base import Grader

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def find_benchmark_dir(task_id: str, repo_root: pathlib.Path = REPO_ROOT) -> pathlib.Path:
    for task_yaml in sorted((repo_root / "benchmarks").rglob("task.yaml")):
        with open(task_yaml, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if data.get("id") == task_id:
            return task_yaml.parent
    raise ValueError(f"Task '{task_id}' not found in benchmarks/")


def list_task_ids(repo_root: pathlib.Path = REPO_ROOT) -> list[str]:
    ids = []
    for task_yaml in sorted((repo_root / "benchmarks").rglob("task.yaml")):
        with open(task_yaml, encoding="utf-8") as fh:
            ids.append(yaml.safe_load(fh)["id"])
    return ids


def load_grader(benchmark_dir: pathlib.Path) -> Grader:
    grader_file = benchmark_dir / "grader" / "grader.py"
    if not grader_file.exists():
        raise FileNotFoundError(f"Grader file not found at {grader_file}")

    spec = importlib.util.spec_from_file_location("benchmark_grader", grader_file)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(benchmark_dir / "grader"))
    sys.path.insert(0, str(benchmark_dir / "data"))
    spec.loader.exec_module(mod)

    for _, obj in inspect.getmembers(mod, inspect.isclass):
        if issubclass(obj, Grader) and obj is not Grader:
            return obj()
    raise RuntimeError("No Grader subclass found in grader.py")
