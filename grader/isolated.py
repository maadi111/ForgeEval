"""Run a grader in a separate, resource-limited process with a scrubbed environment.

Why: graders import and execute *candidate* code. Running that inside the harness process
would let a candidate read the harness' environment (API keys), crash the harness, or hang it.
The isolated mode gives: a fresh interpreter, a minimal environment (no secrets), a scratch
working directory, CPU-time / file-size / process limits, and a wall-clock timeout.

This is process-level isolation, not a security boundary against a determined attacker; for
untrusted submissions use the Docker mode (``sandbox="docker"``), see docs/SANDBOX.md.
"""

from __future__ import annotations

import json
import os
import pathlib
import resource
import subprocess
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
MARKER = "@@FORGEEVAL_RESULT@@"

_PASS_ENV = ("PATH", "LANG", "LC_ALL", "FORGEEVAL_PRIVATE_SEED", "OMP_NUM_THREADS")


def _limits(cpu_seconds: int, fsize_mb: int):
    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_mb << 20, fsize_mb << 20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.setsid()

    return apply


def _error(task_id: str, kind: str, detail: str) -> dict:
    return {
        "task_id": task_id,
        "passed": False,
        "score": 0.0,
        "components": {},
        "failures": [{"test": kind, "reason": detail[-800:]}],
        "error": kind,
    }


def grade_isolated(
    task_id: str,
    workspace: str | pathlib.Path,
    timeout: int = 600,
    sandbox: str = "process",
) -> dict:
    """Grade *workspace* for *task_id*. Returns the grader result as a dict.

    ``error`` is set (and score is 0) when the candidate crashed, hung or the grader failed.
    """
    workspace = pathlib.Path(workspace).resolve()
    if sandbox == "docker":
        return _grade_docker(task_id, workspace, timeout)

    with tempfile.TemporaryDirectory(prefix="forge_grade_") as scratch:
        env = {k: os.environ[k] for k in _PASS_ENV if k in os.environ}
        env.update({"HOME": scratch, "TMPDIR": scratch, "PYTHONDONTWRITEBYTECODE": "1"})
        cmd = [sys.executable, "-I", str(REPO_ROOT / "grader" / "_child.py"), task_id, str(workspace)]
        # -I (isolated) ignores PYTHON* vars, so pass the repo on sys.path inside _child.py.
        try:
            proc = subprocess.run(
                cmd,
                cwd=scratch,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                preexec_fn=_limits(cpu_seconds=timeout * 2, fsize_mb=512),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return _error(task_id, "timeout", f"grading exceeded {timeout}s")
    return _parse(task_id, proc.stdout, proc.stderr, proc.returncode)


def _parse(task_id: str, stdout: str, stderr: str, code: int) -> dict:
    if MARKER in stdout:
        return json.loads(stdout.rsplit(MARKER, 1)[1].strip().splitlines()[0])
    return _error(task_id, "grader_crash", f"exit={code}: {(stderr or stdout)[-600:]}")


def _grade_docker(task_id: str, workspace: pathlib.Path, timeout: int) -> dict:
    image = os.environ.get("FORGEEVAL_SANDBOX_IMAGE", "forgeeval/sandbox:latest")
    cmd = [
        "docker", "run", "--rm", "--network", "none", "--read-only",
        "--user", "10001:10001", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--memory", "4g", "--cpus", "2.0", "--pids-limit", "128",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=512m",
        "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{REPO_ROOT}:/repo:ro", "-v", f"{workspace}:/ws:ro",
    ]
    if os.environ.get("FORGEEVAL_PRIVATE_SEED"):
        cmd += ["-e", "FORGEEVAL_PRIVATE_SEED"]
    cmd += [image, "python", "-I", "/repo/grader/_child.py", task_id, "/ws"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return _error(task_id, "timeout", f"grading exceeded {timeout}s")
    return _parse(task_id, proc.stdout, proc.stderr, proc.returncode)
