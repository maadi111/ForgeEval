"""Run LLM agents on ForgeEval tasks, several attempts each, with a hard token budget.

Results are appended to <out>/runs.jsonl as they finish, so an interrupted run can be resumed
(finished task/model/attempt triples are skipped). The API key is read from ANTHROPIC_API_KEY
and is never written anywhere.

    python scripts/run_experiment.py --models claude-sonnet-5-5 --attempts 10 --token-budget 8000000
    python scripts/run_experiment.py --trial          # one task, one attempt: shows the real cost
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from agent.llm_agent import LLMBenchmarkAgent, make_client
from agent.runner import AgentEvaluationHarness
from grader.loader import list_task_ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["claude-sonnet-5-5"])
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--attempts", type=int, default=10)
    ap.add_argument("--max-iters", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--token-budget", type=int, default=8_000_000, help="stop after this many input+output tokens")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results/agents")
    ap.add_argument("--statement", choices=["task", "generic", "generic-req"], default="task",
                    help="generic hides the task title/description (symptom-free ablation)")
    ap.add_argument("--trial", action="store_true", help="one task, one attempt")
    a = ap.parse_args()

    tasks = a.tasks or list_task_ids()
    if a.trial:
        tasks, a.attempts = tasks[:1], 1
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "runs.jsonl"
    done = set()
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task_id"], r["model"], r["attempt"]))

    jobs = [(t, m, k) for m in a.models for t in tasks for k in range(a.attempts) if (t, m, k) not in done]
    lock = threading.Lock()
    spent = {"tokens": 0, "stopped": False}

    def run(job):
        task, model, attempt = job
        if spent["stopped"]:
            return
        client = make_client(model, temperature=a.temperature)
        agent = LLMBenchmarkAgent(client, name=model if ":" in model else f"anthropic:{model}", statement=a.statement)
        t0 = time.time()
        try:
            res = AgentEvaluationHarness().run_task(task, agent, a.max_iters)
            rec = {
                "task_id": task, "model": model, "attempt": attempt, "passed": res.success,
                "score": res.score, "components": res.grade_report.get("components", {}),
                "iterations": res.metrics.total_iterations,
                "public_tests_passed": res.metrics.public_tests_passed,
                "token_usage": res.metrics.token_usage, "seconds": round(time.time() - t0, 1),
                "temperature": a.temperature, "statement": a.statement, "error": None,
            }
        except Exception as exc:  # record the failure; do not hide it
            rec = {"task_id": task, "model": model, "attempt": attempt, "passed": False, "score": 0.0,
                   "token_usage": dict(agent.usage), "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                   "seconds": round(time.time() - t0, 1), "temperature": a.temperature, "statement": a.statement}
        used = rec["token_usage"].get("input_tokens", 0) + rec["token_usage"].get("output_tokens", 0)
        with lock:
            spent["tokens"] += used
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if spent["tokens"] >= a.token_budget:
                spent["stopped"] = True
            print(f"{task:28} {model:20} #{attempt:<2} pass={rec['passed']!s:5} score={rec['score']:5.1f} "
                  f"tokens={used:>8} total={spent['tokens']:>9} err={rec['error']}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, jobs))
    print(f"done: {spent['tokens']} tokens; budget stopped early: {spent['stopped']}")


if __name__ == "__main__":
    main()
