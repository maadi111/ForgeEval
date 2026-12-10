"""Provider-agnostic LLM agent for ForgeEval.

The agent sees ONLY what a human candidate sees: the task description, the workspace files
and the PUBLIC test output. It never sees hidden tests, graders or reference solutions (the
harness does not copy them into the workspace directory).

Protocol: each turn the model replies with one JSON object

    {"reasoning": "...", "files": {"features.py": "<complete new file content>"}, "done": false}

The agent writes the files, re-runs the public tests and shows the output to the model. It
stops when the model sets ``"done": true`` or ``max_iterations`` is reached.

API keys are read from ANTHROPIC_API_KEY / OPENAI_API_KEY. No key is ever stored or logged.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import yaml

from agent.protocol import AgentTrajectoryStep, BenchmarkAgent

TEXT_SUFFIXES = {".py", ".md", ".txt", ".yaml", ".yml", ".toml", ".cfg"}
WRITABLE_SUFFIXES = {".py", ".txt"}
MAX_FILE_BYTES = 40_000
MAX_CONTEXT_BYTES = 120_000


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, messages: list[dict[str, str]]) -> LLMResponse: ...


class AnthropicClient:
    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 8000):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self._key = os.environ.get("ANTHROPIC_API_KEY")
        if not self._key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")

    def complete(self, system: str, messages: list[dict[str, str]]) -> LLMResponse:
        r = httpx.post(
            os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com") + "/v1/messages",
            headers={"x-api-key": self._key, "anthropic-version": "2023-06-01"},
            json={"model": self.model, "max_tokens": self.max_tokens,
                  "temperature": self.temperature, "system": system, "messages": messages},
            timeout=300,
        )
        r.raise_for_status()
        d = r.json()
        text = "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text")
        u = d.get("usage", {})
        return LLMResponse(text, u.get("input_tokens", 0), u.get("output_tokens", 0))


class OpenAIClient:
    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 8000):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self._key = os.environ.get("OPENAI_API_KEY")
        if not self._key:
            raise RuntimeError("OPENAI_API_KEY is not set")

    def complete(self, system: str, messages: list[dict[str, str]]) -> LLMResponse:
        r = httpx.post(
            os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions",
            headers={"Authorization": f"Bearer {self._key}"},
            json={"model": self.model, "temperature": self.temperature,
                  "messages": [{"role": "system", "content": system}, *messages]},
            timeout=300,
        )
        r.raise_for_status()
        d = r.json()
        u = d.get("usage", {})
        return LLMResponse(d["choices"][0]["message"]["content"] or "",
                           u.get("prompt_tokens", 0), u.get("completion_tokens", 0))


class OpenAICompatClient:
    """Chat-completions client for OpenAI-style APIs (OpenAI, Groq, OpenRouter). Key comes from an env var only."""

    def __init__(self, model: str, base_url: str, key_env: str, temperature: float = 0.0,
                 max_tokens: int = 8000, extra_headers: dict[str, str] | None = None):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self._base, self._extra = base_url.rstrip("/"), extra_headers or {}
        self._key = os.environ.get(key_env)
        if not self._key:
            raise RuntimeError(f"{key_env} is not set")

    def complete(self, system: str, messages: list[dict[str, str]]) -> LLMResponse:
        for attempt in range(6):  # free tiers rate-limit: back off on 429 / 5xx
            r = httpx.post(
                self._base + "/chat/completions",
                headers={"Authorization": f"Bearer {self._key}", **self._extra},
                json={"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                      "messages": [{"role": "system", "content": system}, *messages]},
                timeout=300,
            )
            if r.status_code in (429, 500, 502, 503, 529) and attempt < 5:
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            r.raise_for_status()
            break
        d = r.json()
        u = d.get("usage", {})
        return LLMResponse(d["choices"][0]["message"]["content"] or "",
                           u.get("prompt_tokens", 0), u.get("completion_tokens", 0))


class GeminiClient:
    """Google Generative Language API (free-tier key via AI Studio). Key comes from GEMINI_API_KEY only."""

    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 8000):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self._key = os.environ.get("GEMINI_API_KEY")
        if not self._key:
            raise RuntimeError("GEMINI_API_KEY is not set")

    def complete(self, system: str, messages: list[dict[str, str]]) -> LLMResponse:
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in messages]
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                "generationConfig": {"temperature": self.temperature, "maxOutputTokens": self.max_tokens}}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        for attempt in range(6):
            r = httpx.post(url, headers={"x-goog-api-key": self._key}, json=body, timeout=300)
            if r.status_code in (429, 500, 502, 503) and attempt < 5:
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            r.raise_for_status()
            break
        d = r.json()
        parts = (d.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        u = d.get("usageMetadata", {})
        return LLMResponse("".join(p.get("text", "") for p in parts if not p.get("thought")),
                           u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0))


def make_client(spec: str, temperature: float = 0.0) -> LLMClient:
    """spec is '<provider>:<model>'; a bare model id means Anthropic."""
    provider, _, model = spec.partition(":")
    if not model:
        return AnthropicClient(spec, temperature=temperature)
    if provider == "anthropic":
        return AnthropicClient(model, temperature=temperature)
    if provider == "gemini":
        return GeminiClient(model, temperature=temperature)
    if provider == "groq":
        return OpenAICompatClient(model, "https://api.groq.com/openai/v1", "GROQ_API_KEY", temperature)
    if provider == "openrouter":
        return OpenAICompatClient(model, "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", temperature)
    raise ValueError(f"unknown provider: {provider}")


GENERIC_STATEMENT = (
    "This code runs and passes its public tests, but it contains one or more latent defects that make "
    "it behave incorrectly in production. Find and fix every defect. Hidden tests check the underlying "
    "properties, not the exact code."
)

SYSTEM_PROMPT = """You are an ML engineer fixing a bug in a code workspace. The code runs and \
looks plausible but has a latent defect that the public tests do not fully expose. Hidden \
tests will check the underlying property (correctness on unseen data, invariants, latency, \
robustness), so fix the root cause, never special-case inputs, never edit tests, never \
hardcode outputs.

Reply with ONE JSON object and nothing else:
{"reasoning": "<short diagnosis>", "files": {"<relative path>": "<COMPLETE new file content>"}, "done": <true|false>}
Only .py and .txt files in the workspace may be written. Set "done": true when you believe \
the fix is complete."""


def _read_workspace(ws: pathlib.Path, hide_docs: bool = False) -> str:
    parts, used = [], 0
    for path in sorted(ws.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        rel = path.relative_to(ws).as_posix()
        if hide_docs and path.suffix.lower() == ".md":
            continue  # symptom-free mode: documentation may restate the task
        if path.suffix not in TEXT_SUFFIXES:
            parts.append(f"--- {rel} (binary/data file, {path.stat().st_size} bytes, not shown)")
            continue
        data = path.read_text(encoding="utf-8", errors="replace")[:MAX_FILE_BYTES]
        if used + len(data) > MAX_CONTEXT_BYTES:
            parts.append(f"--- {rel} (omitted: context budget)")
            continue
        used += len(data)
        parts.append(f"--- {rel}\n{data}")
    return "\n\n".join(parts)


def extract_json(text: str) -> dict[str, Any]:
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    raw = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    return json.loads(raw)


class LLMBenchmarkAgent(BenchmarkAgent):
    def __init__(self, client: LLMClient, name: str | None = None, statement: str = "task"):
        """statement: "task" shows the task title and description; "generic" hides both and gives
        only a neutral instruction, so the defect must be found from the code and tests alone."""
        if statement not in {"task", "generic", "generic-req"}:
            raise ValueError("statement must be 'task', 'generic' or 'generic-req'")
        self.client = client
        self.statement = statement
        self._name = name or client.model
        self.usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    @property
    def name(self) -> str:
        return self._name

    def solve_task(self, task_id, workspace_dir, task_spec, max_iterations=5):
        from agent.runner import run_public_tests  # local import: avoid cycle

        ws = pathlib.Path(workspace_dir).resolve()
        temp_dir = pathlib.Path(task_spec["temp_dir"])
        traj: list[AgentTrajectoryStep] = []
        t0 = time.time()

        _, out = run_public_tests(temp_dir)
        if self.statement in ("generic", "generic-req"):
            title, desc = "Repair this code", GENERIC_STATEMENT
            hint = task_spec.get("generic_requirements")
            if self.statement == "generic-req" and hint:
                # states what the code must satisfy (the contract), never where or how the defect is
                desc += f"\n\nRequirements the code must satisfy: {hint}"
        else:
            title, desc = task_spec.get("title", task_id), task_spec.get("description", "")
        user = (
            f"Task: {title}\n{desc}\n\n"
            f"Workspace files:\n{_read_workspace(ws, hide_docs=self.statement != 'task')}\n\nPublic test output:\n{out}"
        )
        messages = [{"role": "user", "content": user}]
        traj.append(AgentTrajectoryStep(iteration=0, action="observe_workspace",
                                        observation=out[:1500], timestamp=time.time() - t0))

        for it in range(1, max_iterations + 1):
            resp = self.client.complete(SYSTEM_PROMPT, messages)
            self.usage["calls"] += 1
            self.usage["input_tokens"] += resp.input_tokens
            self.usage["output_tokens"] += resp.output_tokens
            messages.append({"role": "assistant", "content": resp.text})
            try:
                plan = extract_json(resp.text)
            except Exception as exc:  # malformed reply: tell the model and retry
                traj.append(AgentTrajectoryStep(iteration=it, action="parse_error",
                                                observation=str(exc), timestamp=time.time() - t0))
                messages.append({"role": "user", "content": f"Invalid JSON ({exc}). Reply with one JSON object."})
                continue

            applied, rejected = [], []
            for rel, content in (plan.get("files") or {}).items():
                target = (ws / rel).resolve()
                ok = (
                    ws in target.parents
                    and target.suffix in WRITABLE_SUFFIXES
                    and "tests" not in pathlib.PurePosixPath(rel).parts
                    and isinstance(content, str)
                )
                if ok:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                    applied.append(rel)
                else:
                    rejected.append(rel)
            _, out = run_public_tests(temp_dir)
            traj.append(AgentTrajectoryStep(
                iteration=it, action="apply_patch", target_file=",".join(applied) or None,
                diff=str(plan.get("reasoning", ""))[:2000],
                observation=(f"rejected writes: {rejected}\n" if rejected else "") + out[:1500],
                timestamp=time.time() - t0))
            if plan.get("done"):
                break
            messages.append({"role": "user", "content": f"Files written: {applied}. "
                             f"Public test output:\n{out}\nContinue, or set done=true if finished."})
        return traj


def load_task_text(task_dir: pathlib.Path) -> dict[str, Any]:
    return yaml.safe_load((task_dir / "task.yaml").read_text(encoding="utf-8"))
