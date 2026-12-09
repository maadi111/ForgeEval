"""Tests for the LLM agent loop using a scripted fake client (no network, no API key).

These tests verify harness mechanics only (file application, path restrictions, grading,
secret isolation). They say nothing about how well any real model performs.
"""

import json
import pathlib

from agent.llm_agent import LLMBenchmarkAgent, LLMResponse
from agent.runner import AgentEvaluationHarness
from grader.isolated import grade_isolated

REPO = pathlib.Path(__file__).resolve().parents[1]


class ScriptedClient:
    model = "scripted"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def complete(self, system, messages):
        self.calls += 1
        return LLMResponse(self.replies.pop(0), 10, 5)


def test_agent_applies_files_and_is_graded():
    fixed = (REPO / "benchmarks/feature-leakage/reference/solution-a/features.py").read_text()
    reply = json.dumps({"reasoning": "shift target", "files": {"features.py": fixed}, "done": True})
    agent = LLMBenchmarkAgent(ScriptedClient([reply]))
    res = AgentEvaluationHarness().run_task("feature-leakage-v1", agent, max_iterations=2)
    assert res.success and res.score == 100.0
    assert res.metrics.token_usage["input_tokens"] == 10
    assert res.metrics.public_tests_passed is True


def test_agent_cannot_write_tests_or_outside_workspace():
    evil = json.dumps({"files": {"../escape.py": "x=1", "tests/public/test_x.py": "x=1"}, "done": True})
    agent = LLMBenchmarkAgent(ScriptedClient([evil]))
    res = AgentEvaluationHarness().run_task("feature-leakage-v1", agent, max_iterations=1)
    assert not res.success  # buggy workspace untouched
    assert any("rejected writes" in (t.observation or "") for t in res.trajectory)


def test_unchanged_workspace_matches_documented_baseline():
    res = AgentEvaluationHarness().run_task(
        "feature-leakage-v1", LLMBenchmarkAgent(ScriptedClient(['{"files": {}, "done": true}'])), 1
    )
    assert res.score == 85.0 and not res.success


def test_grader_subprocess_does_not_inherit_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "features.py").write_text(
        "import os\nassert 'ANTHROPIC_API_KEY' not in os.environ\n"
        "FEATURE_COLS=[]\nTARGET_COL='sales'\ndef build_features(df):\n    return df\n"
    )
    r = grade_isolated("feature-leakage-v1", ws)
    # the module imported fine (assertion did not fire) so no 'Cannot import' failure
    assert not any("Cannot import" in f["reason"] for f in r["failures"])
