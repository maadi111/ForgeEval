"""Trivial baseline agents used as lower bounds in experiments."""

from __future__ import annotations

import time
from typing import Any

from agent.protocol import AgentTrajectoryStep, BenchmarkAgent


class NoOpAgent(BenchmarkAgent):
    """Submits the buggy workspace unchanged (lower bound: score of the starting point)."""

    @property
    def name(self) -> str:
        return "noop-baseline"

    def solve_task(
        self,
        task_id: str,
        workspace_dir: str,
        task_spec: dict[str, Any],
        max_iterations: int = 5,
    ) -> list[AgentTrajectoryStep]:
        return [
            AgentTrajectoryStep(
                iteration=1,
                action="submit_unchanged",
                observation="No modification made.",
                timestamp=time.time(),
            )
        ]
