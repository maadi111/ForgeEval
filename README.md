# ForgeEval

A benchmark for **ML-engineering failure modes** that ordinary unit tests do not catch, together with a
way to check that the graders themselves are sound.

Each task gives a solver (a human or an AI agent) a small, realistic ML codebase that *looks* fine and
passes its public tests, but is wrong in a way that only shows up under production conditions:
leakage that inflates a metric, a serving path that disagrees with the training path, results that
change with batch size, an evaluator that can be gamed. The grader checks **behavioural invariants**
(for example "the model must not change when only the test split changes"), not a reference patch.

> **Status.** The harness, twelve tasks, the grader-validation study and an agent study are complete
> and reproducible. **Key finding of the agent study: the tasks are currently too easy for Claude models**
> (see [Agent results](#agent-results)). Nothing in this repository reports a score that was not measured.

## Tasks

| Task | Failure mode | What the grader checks |
|---|---|---|
| `feature-leakage-v1` | Rolling features include the current target | feature definitions, row-order and input-mutation robustness, future-perturbation probe |
| `preprocessing-leakage-v1` | Scaler and feature selection fitted on train **and test** (incl. test labels) | AUC on pure-noise data stays near chance; changing only the test split must not change the model |
| `group-leakage-v1` | Row-level CV splits the same entity across train and test | folds are group-disjoint; CV score on group-level noise stays near chance; every row tested once |
| `train-serve-skew-v1` | Online path skips a transform and fills missing values differently | online/offline score parity on normal, missing and unseen-category records; online AUC; constant-column robustness |
| `model-serving-v1` | Batching and key order change predictions | batch invariance, key-permutation invariance, concurrency, empty batch |
| `retrieval-drift-v1` | Unnormalised embeddings and truncated queries | recall under drift, score bounds, ranking/`top_k` contract, out-of-vocabulary queries |
| `gpu-optimization-v1` | Per-item loop, autograd on, training mode | numerical equivalence, latency **relative to the shipped pipeline on the same machine**, memory |
| `adversarial-grading-v1` | An evaluator that can be fooled | rejects memorisation, constant, order-dependent, tampering, raising and wrong-length models |
| `evaluation-compound-v1` | Three defects across three files: row-level CV splits, scaler and feature selection fitted on all data | folds group-disjoint and covering; noise AUC near chance; real signal retained |
| `serving-compound-v1` | Three defects: batch refits statistics, online path skips a transform, missing values filled differently | online/batch parity, batch invariance, missing-field parity, unseen category |
| `metrics-hardening-v1` | Metrics that are wrong on ties and degenerate predictions, accept bad input and mutate their inputs | tied-score AUC, finite precision/F1, calibration error at 0 and 1, `ValueError` on invalid input, no input mutation |
| `event-features-v1` | Six defects across six modules of an event-feature pipeline (timezone, replays, missing-amount sentinel, window anchor, future events, boundary) | features match an independent reference; per-defect probes; contract in `schema.py` |

Workspaces contain no comments that reveal the bug. Every task has two independent reference
solutions, and most tasks also ship a *partial fix* that must be rejected.

### Verified scores (this repository, `python -m validation.run_validation`)

| Task | Shipped workspace | Reference A | Reference B | Partial fix |
|---|---|---|---|---|
| feature-leakage | 70.0 fail | 100 pass | 100 pass | n/a |
| preprocessing-leakage | 40.0 fail | 100 pass | 100 pass | 40.0 fail |
| group-leakage | 35.0 fail | 100 pass | 100 pass | 90.0 fail |
| train-serve-skew | 15.0 fail | 100 pass | 100 pass | 75.0 fail |
| model-serving | 65.0 fail | 100 pass | 100 pass | n/a |
| retrieval-drift | 80.0 fail | 100 pass | 100 pass | n/a |
| gpu-optimization | 60.0 fail | 100 pass | 100 pass | n/a |
| adversarial-grading | 92.5 fail | 100 pass | 100 pass | n/a |

The verdict (pass/fail) is the primary result. The numeric score is a diagnostic: a task can score
above 90 and still fail because a *critical* check failed.

## Are the graders any good? Grader validation

A benchmark is only as trustworthy as its grader, so the graders are tested directly
([`validation/`](validation), raw data in [`results/validation/`](results/validation)):

1. **Known-good** candidates (both references, plus each re-printed through `ast.unparse`) must pass.
2. **Known-bad** candidates (shipped workspace, partial fixes) must fail.
3. **Mutation analysis.** Random single-fault AST mutants of the reference solutions (operator swaps,
   constant shifts, boolean flips, call removals, statement deletions), restricted to the files a solver
   may edit, must be rejected unless they are genuinely equivalent.

Result on 512 mutants across the 12 tasks (see [`SUMMARY.md`](results/validation/SUMMARY.md)):

* Known-good: 48 of 48 accepted. Known-bad: 24 of 24 rejected.
* 349 mutants killed (68.2 % raw).
* 163 survived. 109 were labelled *equivalent* or *acceptable alternative* by rules that look at the
  mutated line (for example a changed random seed or hyper-parameter the task does not fix); each label
  carries its reason in [`validation/triage.json`](validation/triage.json).
* 54 survivors are **unexplained** and are treated as potential grader gaps.
* Adjusted mutation score 86.6 % (95 % Wilson interval 82.9 to 89.6 %).

Caveats: the triage was done by the author, not independently; mutants are a random sample, not an
exhaustive enumeration; and mutation analysis only measures sensitivity to *small* faults.

The first run of this study found real gaps (for instance a wrong lag definition still passed
`feature-leakage`, and `gpu-optimization` accepted a pipeline that broke batch invariance). They were
fixed and the study re-run; the numbers above are from after those fixes.

## Held-out grading data

Every grader is in this public repository, so any fixed seed can be memorised. If the environment variable
`FORGEEVAL_PRIVATE_SEED` is set, the three newest tasks (`preprocessing-leakage`, `group-leakage`,
`train-serve-skew`) re-derive all their grader seeds from it, giving a private split
([`grader/seeds.py`](grader/seeds.py)). References pass under a private seed. The other five tasks still
use fixed fixtures and are **not** protected against memorisation; this is a known limitation.

Canary string, to keep this benchmark out of training corpora:
`FORGEEVAL-CANARY-7c1e5d0a-2b4f-4a9e-9f63-forgeeval-benchmark-data-do-not-train`

## Grading isolation

Candidate code is graded in a **separate Python process** (`-I`, scrubbed environment so API keys are not
inherited, resource limits, wall-clock timeout, scratch working directory) via
[`grader/isolated.py`](grader/isolated.py). A Docker mode (`--network none`, read-only root, all
capabilities dropped) is implemented but **has not been tested in this repository's CI**; treat the
process mode as a convenience boundary, not a security sandbox against hostile code.

## Agent results

Two Claude models, all 10 tasks, 10 attempts each, up to 8 iterations, temperature 1.0, 2026-12-09.
Raw data: [`results/agents/runs.jsonl`](results/agents/runs.jsonl) and
[`results/agents_generic/runs.jsonl`](results/agents_generic/runs.jsonl).

| Condition | Agent | Pass rate (95 % CI) | Mean score |
|---|---|---|---|
| task statement names the symptom | claude-haiku-5-5 | 99 / 100 (94.6 to 99.8 %) | 99.6 |
| task statement names the symptom | claude-sonnet-5-5 | 99 / 100 (94.6 to 99.8 %) | 99.3 |
| symptom-free (title, description and docs hidden) | claude-haiku-5-5 | 87 / 100 (79.0 to 92.2 %) | 97.8 |
| symptom-free (title, description and docs hidden) | claude-sonnet-5-5 | 89 / 100 (81.4 to 93.7 %) | 99.4 |

With only a requirements sentence per task (no symptom, location or fix; `--statement generic-req`; 200 runs,
[`results/agents_generic_req/runs.jsonl`](results/agents_generic_req/runs.jsonl)), both Claude models pass 92/100.
Nine of ten tasks stay near-saturated; the exceptions are `adversarial-grading` (7/20) and `gpu-optimization` (17/20).

An eleventh task, `metrics-hardening`, was added later (not in the 200-run counts). After its contract was clarified,
Claude passed 40/40 and `gemini-3.5-flash-lite` 8/10, so it separates weaker models only. Its first, ambiguous
version (Sonnet 2/10) was discarded as a specification gap; see paper Section 7.

A twelfth task, `event-features`, was built to be harder. With its contract fully stated, Sonnet passed 30/30,
Haiku 24/30 and `gemini-3.5-flash-lite` 2/10: the first task where a Claude model is not at the ceiling, though
Sonnet still is. Its first version had contract gaps (70 runs discarded); see paper Section 7.

Models from other families (Google Gemini API free tier, task condition only; raw data in
[`results/agents_other/runs.jsonl`](results/agents_other/runs.jsonl)):

| Agent | Runs | Pass rate (95 % CI) | Mean score |
|---|---|---|---|
| gemini-3.5-flash-lite | 100 | 68 / 100 (58.3 to 76.3 %) | 87.4 |
| gemma-4-31b-it (open weights) | 32 | 25 / 32 (61.2 to 89.0 %) | 84.2 |

`gemini-3.5-flash` is limited to 20 requests/day on the free tier, so it has only 2 runs and is not
reported. Rate-limit failures are logged separately, not counted as failures.

The benchmark is still **saturated** for the Claude models, but not for the weaker model:
`gemini-3.5-flash-lite` scored 0/10 on `model-serving`, `evaluation-compound` and `adversarial-grading`,
so the tasks do separate models. The two three-defect compound tasks were solved by Claude 39 of 40
times with the symptom named and 40 of 40 times without it. `adversarial-grading` fell from 20/20 to 0/20
for Claude when its README was hidden; those runs lost points only on the adversarial probes. The unchanged workspace already fails exactly
three probes (memorisation, constant predictor, order dependence), and the generic statement never says the
evaluator must detect them, so this looks like a requirement the solver cannot see rather than genuine
difficulty (re-run with failure messages: Sonnet fixed order dependence but still accepted constant and memorising models; Haiku made no progress). When the statement lists the threats the evaluator must reject, the pass rate becomes 7/20 (Sonnet 4/10, Haiku 3/10), the one place the Claude models do not pass nearly everything (paper Section 7). Details and
caveats are in [`paper/paper.md`](paper/paper.md), Section 7.

## Running an agent

```bash
# sanity checks that need no API key
python -m agent.runner --task feature-leakage-v1 --agent noop      # lower bound: changes nothing
python -m agent.runner --task feature-leakage-v1 --agent oracle    # upper bound: copies a reference solution

# real LLM agents (need your own key); batch runner with a token budget:
#   ANTHROPIC_API_KEY=... python scripts/run_experiment.py --models <model-id> --attempts 10 --token-budget 8000000
#   other providers: --models gemini:<model> | groq:<model> | openrouter:<model> with GEMINI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY
# single run:
export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY
python -m agent.runner --task feature-leakage-v1 --agent anthropic:<model-id> --max-iters 8
python -m agent.runner --task feature-leakage-v1 --agent openai:<model-id>   --max-iters 8
```

The `oracle` agent is **not** an AI agent: it copies the reference solution and exists only to confirm the
harness can reach full marks. The LLM agent sees only the workspace and the public tests, may write
`.py`/`.txt` files outside `tests/`, and its token usage and trajectory are recorded.

## Quick start

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"
python scripts/generate_all_data.py
pytest -q tests                      # includes: every task rejects its baseline and accepts both references
python scripts/run_benchmark.py --task train-serve-skew-v1 --workspace benchmarks/train-serve-skew/reference/solution-a
python -m validation.run_validation --mutants 40 --workers 2     # reproduce the grader study (about 30 min)
python -m validation.summarize
```

## Dashboard

`dashboard/` is a static demo UI. **Its numbers are sample data** (a banner says so); it is not connected to
real agent runs.

## Layout

```text
benchmarks/<task>/   task.yaml, workspace/ (buggy), reference/solution-{a,b}, grader/, tests/
grader/              loader, process/Docker isolation, private-seed support
agent/               harness, oracle/no-op baselines, LLM agent
validation/          mutation analysis, triage, summary
results/validation/  raw validation data and SUMMARY.md
paper/               draft write-up (see paper/paper.md)
tests/               platform and per-task tests
```

## License

MIT
