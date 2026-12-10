"""Run one task several times and tally which grader failures occur (uses the same agent harness)."""
from __future__ import annotations

import argparse
import collections
import json

from agent.llm_agent import LLMBenchmarkAgent, make_client
from agent.runner import AgentEvaluationHarness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--attempts", type=int, default=5)
    ap.add_argument("--statement", choices=["task", "generic", "generic-req"], default="generic")
    ap.add_argument("--max-iters", type=int, default=8)
    a = ap.parse_args()
    tally: collections.Counter[str] = collections.Counter()
    passed = 0
    for k in range(a.attempts):
        agent = LLMBenchmarkAgent(make_client(a.model, temperature=1.0), name=a.model, statement=a.statement)
        res = AgentEvaluationHarness().run_task(a.task, agent, a.max_iters)
        passed += bool(res.success)
        fails = res.grade_report.get("failures", [])
        print(f"attempt {k}: passed={res.success} score={res.score} failures={len(fails)}", flush=True)
        for f in fails:
            tally[f"{f.get('test')}: {str(f.get('reason'))[:160]}"] += 1
    print(json.dumps({"task": a.task, "model": a.model, "statement": a.statement, "passed": f"{passed}/{a.attempts}",
                      "failure_counts": dict(tally.most_common())}, indent=2))


if __name__ == "__main__":
    main()
