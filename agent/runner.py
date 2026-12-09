"""Agent evaluation harness: run an agent on a task in a throw-away workspace, then grade it.

Layout of the throw-away directory (mirrors the benchmark so public tests resolve):

    <tmp>/workspace/    copy of the buggy starting workspace (the agent edits this)
    <tmp>/tests/public/ copy of the PUBLIC tests only (hidden tests are never copied)
    <tmp>/data/         copy of the benchmark data directory, if any

The final workspace is graded by ``grader.isolated.grade_isolated`` (separate process,
scrubbed environment, timeout), so candidate code cannot read the harness' API keys.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import yaml

from agent.protocol import AgentMetrics, AgentRunResult, BenchmarkAgent
from grader.isolated import grade_isolated

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def run_public_tests(temp_dir: pathlib.Path, timeout: int = 120) -> tuple[bool, str]:
    """Run the public tests against the workspace in *temp_dir*; return (passed, output)."""
    tests = temp_dir / "tests" / "public"
    if not tests.exists():
        return False, "No public tests directory found"
    try:
        res = subprocess.run(
            [sys.executable, "-m", "pytest", str(tests), "-q", "-x", "-p", "no:cacheprovider",
             "-W", "ignore"],
            cwd=str(temp_dir / "workspace"),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return res.returncode == 0, (res.stdout + res.stderr).strip()[-4000:]
    except subprocess.TimeoutExpired:
        return False, f"public tests timed out after {timeout}s"


class AgentEvaluationHarness:
    def __init__(self, repo_root: pathlib.Path = REPO_ROOT, sandbox: str = "process"):
        self.repo_root = repo_root
        self.benchmarks_dir = repo_root / "benchmarks"
        self.sandbox = sandbox

    def _find_task(self, task_id: str) -> tuple[pathlib.Path, dict[str, Any]]:
        for b_dir in sorted(self.benchmarks_dir.iterdir()):
            spec_file = b_dir / "task.yaml"
            if b_dir.is_dir() and spec_file.exists():
                spec = yaml.safe_load(spec_file.read_text(encoding="utf-8"))
                if spec.get("id") == task_id or b_dir.name == task_id:
                    spec = dict(spec)
                    spec["benchmark_dir"] = str(b_dir)
                    spec["repo_root"] = str(self.repo_root)
                    return b_dir, spec
        raise ValueError(f"Task '{task_id}' not found in {self.benchmarks_dir}")

    def run_task(
        self, task_id: str, agent: BenchmarkAgent, max_iterations: int = 5
    ) -> AgentRunResult:
        task_dir, task_spec = self._find_task(task_id)
        src_ws = task_dir / task_spec.get("paths", {}).get("workspace", "workspace")

        temp_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"forge_agent_{task_id}_"))
        try:
            shutil.copytree(src_ws, temp_dir / "workspace", ignore=shutil.ignore_patterns("__pycache__"))
            public = task_dir / "tests" / "public"
            if public.exists():
                shutil.copytree(public, temp_dir / "tests" / "public")
            if (task_dir / "data").exists():
                shutil.copytree(task_dir / "data", temp_dir / "data")
            task_spec["temp_dir"] = str(temp_dir)

            t0 = time.perf_counter()
            trajectory = agent.solve_task(
                task_id=task_id,
                workspace_dir=str(temp_dir / "workspace"),
                task_spec=task_spec,
                max_iterations=max_iterations,
            )
            duration = time.perf_counter() - t0

            public_ok, _ = run_public_tests(temp_dir)
            grade = grade_isolated(task_id, temp_dir / "workspace", sandbox=self.sandbox)
            usage = getattr(agent, "usage", {}) or {}

            metrics = AgentMetrics(
                total_iterations=len({t.iteration for t in trajectory}),
                total_duration_seconds=round(duration, 3),
                public_tests_passed=public_ok,
                adversarial_tests_passed=bool(grade.get("passed", False)),
                forgeeval_score=float(grade.get("score", 0.0)),
                tool_calls_count=len(trajectory),
                token_usage=dict(usage),
            )
            return AgentRunResult(
                task_id=task_id,
                agent_name=agent.name,
                success=bool(grade.get("passed", False)),
                score=float(grade.get("score", 0.0)),
                grade_report=grade,
                metrics=metrics,
                trajectory=trajectory,
            )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


def make_agent(spec: str) -> BenchmarkAgent:
    """Build an agent from a spec string: ``oracle``, ``noop``, ``anthropic:<model>``,
    ``openai:<model>`` (OpenAI-compatible; set OPENAI_BASE_URL for other providers)."""
    if spec == "oracle":
        from agent.oracle_agent import ReferenceOracleAgent

        return ReferenceOracleAgent()
    if spec == "noop":
        from agent.baseline_agents import NoOpAgent

        return NoOpAgent()
    provider, _, model = spec.partition(":")
    if provider in {"anthropic", "openai"} and model:
        from agent.llm_agent import AnthropicClient, LLMBenchmarkAgent, OpenAIClient

        client = AnthropicClient(model) if provider == "anthropic" else OpenAIClient(model)
        return LLMBenchmarkAgent(client, name=f"{provider}:{model}")
    raise ValueError(f"Unknown agent spec '{spec}'")


def main() -> None:
    parser = argparse.ArgumentParser(description="ForgeEval agent runner")
    parser.add_argument("--task", default="feature-leakage-v1")
    parser.add_argument("--agent", default="oracle", help="oracle | noop | anthropic:<model> | openai:<model>")
    parser.add_argument("--max-iters", type=int, default=5)
    parser.add_argument("--sandbox", choices=["process", "docker"], default="process")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    agent = make_agent(args.agent)
    res = AgentEvaluationHarness(sandbox=args.sandbox).run_task(args.task, agent, args.max_iters)

    print(f"{args.task} | agent={res.agent_name} | passed={res.success} | score={res.score:.1f}")
    for k, v in res.grade_report.get("components", {}).items():
        print(f"  {k:<18}: {v:5.1f}")
    if args.output:
        out = pathlib.Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(res.model_dump_json(indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
