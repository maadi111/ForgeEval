"""Every task must: reject its shipped workspace, accept both references, reject partial fixes."""

from __future__ import annotations

import pytest

from grader.isolated import grade_isolated
from grader.loader import find_benchmark_dir, list_task_ids

TASKS = list_task_ids()


def _dir(task_id: str):
    return find_benchmark_dir(task_id)


@pytest.mark.parametrize("task_id", TASKS)
def test_baseline_rejected(task_id):
    r = grade_isolated(task_id, _dir(task_id) / "workspace")
    assert r["passed"] is False


@pytest.mark.parametrize("task_id", TASKS)
@pytest.mark.parametrize("ref", ["solution-a", "solution-b"])
def test_references_accepted(task_id, ref):
    r = grade_isolated(task_id, _dir(task_id) / "reference" / ref)
    assert r["passed"] is True and r["score"] >= 99.0, r["failures"]


@pytest.mark.parametrize("task_id", TASKS)
def test_partial_fixes_rejected(task_id):
    for part in sorted((_dir(task_id) / "reference").glob("partial-*")):
        r = grade_isolated(task_id, part)
        assert r["passed"] is False, part.name
