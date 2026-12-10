# ForgeEval: Behavioural-Invariant Tasks for ML Engineering, and a Mutation-Based Audit of Their Graders

**Muhammad Hammad Latif**
Draft, December 2026. Not peer reviewed.

> **Status of this draft.** All results reported here were measured in this repository and can be
> regenerated with the commands in Section 9. Statements marked *[TODO]* need the author's input before
> submission. The main empirical finding of the agent study (Section 7) is a **ceiling effect**: the
> two Claude models tested solve almost every task, so the tasks as currently written do not separate
> strong models.

## Abstract

Code-generation benchmarks usually accept a patch when it passes a fixed set of tests, and recent work
shows that such tests are often too weak to separate correct from incorrect patches. Machine-learning
engineering has a harder version of this problem: the most damaging bugs (data leakage, train/serve
skew, batch-dependent predictions) leave unit tests green and only show up as a wrong *behaviour*.
We present ForgeEval, a set of twelve ML-engineering repair tasks whose graders check behavioural
invariants rather than a reference patch (for example, "the fitted model must not change when only the
test split changes"). We also audit the graders themselves: we run them on known-good and known-bad
candidates and on 512 single-fault mutants of the reference solutions. The first audit exposed real
grader gaps, which we fixed; after the fixes, 349 of 512 mutants were rejected, and 109 of the 163 survivors were judged equivalent or acceptable alternatives (adjusted mutation score 86.6 %, 95 % Wilson interval 82.9 to 89.6 %), leaving 54 unexplained survivors that we report as open gaps. The triage uses rules written by the author and has not been independently reviewed. We
describe a harness for evaluating LLM agents with process-isolated grading and a private-seed split
for held-out data. In an agent study (two Claude models, 10 attempts per task, 200 runs per condition), 198 of 200 runs passed when the task statement describes the symptom, so the benchmark is saturated for current Claude models, while a weaker free-tier model (`gemini-3.5-flash-lite`) passed 68 of 100, so the tasks do separate models. With the title, description and workspace documentation hidden (symptom-free), 176 of 200 runs passed; the drop is almost entirely one task, `adversarial-grading`, which went from 20/20 to 0/20. We discuss what this does and does not show.

## 1. Introduction

Benchmarks for coding agents typically score a candidate by running tests. This works only if the tests
discriminate. UTBoost found that SWE-bench contains task instances whose tests are insufficient and that
hundreds of patches labelled as passing were in fact wrong, changing leaderboard rankings
(Yu et al., 2025). A broader review of agentic benchmarks makes the same point about weak outcome
checks (arXiv:2507.02825).

ML engineering is more exposed to this failure. A pipeline can pass every unit test and still leak
test labels into preprocessing, split one entity across train and test, or score a request differently
online than offline. Kapoor and Narayanan (2023) document leakage as a pervasive source of
over-optimistic results across many scientific fields. Existing ML-agent benchmarks measure whether an
agent can *build* a model (MLE-bench, Chan et al., 2025; MLAgentBench, Huang et al., 2024); they do not
primarily test whether an agent can *notice and repair* a latent evaluation or serving defect.

**Contributions.**

1. Eight repair tasks across four failure families (leakage, serving, performance, evaluator integrity),
   each with a hint-free buggy workspace, two independent reference solutions, and, for three tasks, a
   partial fix that the grader must reject.
2. Graders built on *behavioural invariants and perturbation probes* instead of reference patches.
3. A **grader audit**: known-good/known-bad candidates plus mutation analysis restricted to editable
   files, with a reported raw score, a triaged score and an interval. The audit found and drove the fix of
   concrete grader gaps.
4. An evaluation harness with process-isolated grading, secret-free child environments, a
   private-seed held-out split, and honest baselines (no-op and reference-oracle) so that harness
   behaviour is not confused with agent ability.

## 2. Related work

*Code and SWE benchmarks.* SWE-bench (Jimenez et al., 2024) evaluates models on 2,294 real GitHub issues
from 12 Python repositories using the tests of the merged pull requests. UTBoost (Yu et al., 2025)
shows that those tests can be too narrow, augmenting them to find erroneous patches that passed.
ForgeEval's design response is to specify invariants and probe them, and to *test the grader* instead of
assuming it is correct.

*ML-agent benchmarks.* MLE-bench (Chan et al., 2025) uses 75 Kaggle competitions and human leaderboard
baselines; MLAgentBench (Huang et al., 2024) provides 13 ML experimentation tasks. Both centre on
building or improving models. ForgeEval is complementary: the model is already built and the task is to
find and fix a defect that inflates or distorts it.

*Leakage.* Kapoor and Narayanan (2023) give a taxonomy of leakage and survey its prevalence. Our
`preprocessing-leakage` and `group-leakage` tasks operationalise two classes from that taxonomy as
executable checks.

*Mutation testing.* Mutation analysis (DeMillo et al., 1978) estimates the fault-detecting power of a
test suite by injecting small faults. We apply it to *graders*, treating each grader as the test suite
and the reference solution as the program under test.

## 3. Task design

Each task directory contains: a buggy `workspace/`; `reference/solution-a` and `solution-b` (independent
fixes); optional `reference/partial-*` (incomplete fixes); public `tests/public`; a grader; and a
`task.yaml` listing the files a solver may edit.

| Task | Family | Defect | Invariant used by the grader |
|---|---|---|---|
| feature-leakage | leakage | rolling features include the current target | feature values match documented definitions; output invariant to row order; input not mutated |
| preprocessing-leakage | leakage | scaler and selector fitted on train + test | AUC on pure-noise data near chance; model unchanged when only the test split is perturbed |
| group-leakage | leakage | row-level CV across entities | folds group-disjoint; CV on group-level noise near chance; each row tested once |
| train-serve-skew | serving | online path differs from offline | score parity (normal, missing, unseen category); online AUC; constant-column robustness |
| model-serving | serving | batch/key-order dependent predictions | f([A,B]) = [f(A), f(B)]; key-permutation invariance; empty batch; concurrency |
| retrieval-drift | serving | unnormalised vectors, truncated queries | recall under drift; score bounds; ranking and `top_k` contract; all-OOV query |
| gpu-optimization | performance | per-item loop, autograd, train mode | numerical equivalence; speed-up relative to the shipped code on the same machine |
| adversarial-grading | integrity | evaluator can be fooled | rejects memorising, constant, order-dependent, tampering, raising and wrong-length models |
| evaluation-compound | leakage (3 defects) | row-level CV splits, scaler and feature selection fitted on all data | folds group-disjoint and covering; noise AUC near chance; signal retained; across three files |
| serving-compound | serving (3 defects) | batch refits statistics, online path skips a transform and mishandles missing values | online/batch parity, batch invariance, missing-field parity, unseen category |
| metrics-hardening | evaluation / robustness | tied-score AUC, undefined precision/F1, edge-case calibration error, silent acceptance of bad input, in-place mutation | AUC with ties vs reference; finite metrics for degenerate predictions; ECE vs reference incl. scores 0 and 1; `ValueError` on invalid input; inputs unmodified |
| event-features | data pipeline (6 defects, 6 files) | timestamps ignore source timezone, replayed events double-counted, missing-amount sentinel averaged, windows anchored at the latest event, future events used, inclusive window boundary | features match an independent reference; per-defect probes; contract in `schema.py` |

**Hint-free workspaces.** Comments that named the bug were removed; baseline scores were unchanged
by this edit for the five original tasks, indicating the graders did not depend on them.

**Pass rule.** Each grader computes a weighted score from components, but passing additionally
requires that no *critical* component failed. The pass/fail verdict is the primary measurement; the
score is diagnostic. For example, `adversarial-grading`'s shipped workspace scores 92.5 and still fails.

**Hardware independence.** The original `gpu-optimization` grader used an absolute latency limit. It now
times the shipped pipeline on the same machine and requires a 5x speed-up (2x for partial credit), so
the verdict does not depend on absolute hardware speed.

## 4. Grading protocol and held-out data

**Isolation.** Candidate code is graded in a separate interpreter process (`python -I`), with a scrubbed
environment (a test confirms API keys are not inherited), resource limits, a timeout and a scratch
working directory. A Docker mode is implemented but untested; we do not claim a security boundary
against hostile code.

**Private split.** All graders are public, so fixed seeds can be memorised. When `FORGEEVAL_PRIVATE_SEED`
is set, grader seeds are derived as a SHA-256 hash of the secret, a label and the public base seed.
This is implemented for seven of the twelve tasks (the three leakage and skew tasks, the two compound tasks, `metrics-hardening` and `event-features`); the references pass under a private seed. *The other
five tasks use fixed fixtures and are vulnerable to memorisation.*

## 5. Grader audit

**Candidates.** (i) the shipped workspace and partial fixes (must fail); (ii) both references and each
re-printed through `ast.unparse` (must pass); (iii) mutants.

**Mutation operators.** constant shift, boolean flip, comparison flip, arithmetic swap, `and`/`or` swap,
call removal, statement deletion. Mutants are drawn at random (fixed seed) from the editable files of
both references and discarded if the mutation cannot be applied.

**Triage.** A surviving mutant is not necessarily a grader gap. Each survivor was labelled *equivalent*
or *acceptable alternative* only if the reason could be stated from the mutated line itself (for
example: a random seed the task does not fix, or rounding beyond the stated tolerance); everything else
stays *unexplained*. Labels and reasons are in `validation/triage.json`. This triage was performed by
the author and has not been independently reviewed.

### 5.1 Results

Known-good candidates: 48 of 48 accepted. Known-bad: 24 of 24 rejected (12 shipped workspaces and 12
partial fixes).

| Task | Mutants | Killed | Survivors | Equivalent / acceptable | Unexplained | Adjusted score |
|---|---|---|---|---|---|---|
| adversarial-grading | 43 | 21 | 22 | 11 | 11 | 66% |
| evaluation-compound | 47 | 25 | 22 | 22 | 0 | 100% |
| event-features | 45 | 27 | 18 | 9 | 9 | 75% |
| feature-leakage | 40 | 36 | 4 | 0 | 4 | 90% |
| gpu-optimization | 54 | 48 | 6 | 5 | 1 | 98% |
| group-leakage | 40 | 29 | 11 | 11 | 0 | 100% |
| metrics-hardening | 40 | 33 | 7 | 2 | 5 | 87% |
| model-serving | 41 | 29 | 12 | 10 | 2 | 94% |
| preprocessing-leakage | 40 | 34 | 6 | 6 | 0 | 100% |
| retrieval-drift | 40 | 20 | 20 | 12 | 8 | 71% |
| serving-compound | 41 | 22 | 19 | 8 | 11 | 67% |
| train-serve-skew | 41 | 25 | 16 | 13 | 3 | 89% |
| **Total** | **512** | **349** | **163** | **109** | **54** | **86.6 %** (82.9 to 89.6) |

The raw (untriaged) mutation score is 349/512 = 68.2 %. The interval is a 95 % Wilson interval treating
mutants as independent, which they are not exactly (the same line can yield several mutants).

**What the audit changed.** Before the fixes, 114 of the first 339 mutants (the eight original tasks) survived. Examples of concrete defects it
exposed: a wrong lag constant passed `feature-leakage` at a score of 85 because the definition check was
not a critical component; `gpu-optimization` could pass while breaking batch invariance; and the
`train-serve-skew` grader had no check on imputation quality or on zero-variance features. Each was fixed
and the study re-run.

**Weak kills.** 18 of the 242 kills on the eight original tasks (7.4 %) were due to the mutant crashing or timing out rather than
failing a semantic check; 13 of these are in `train-serve-skew`. We did not recount this for the two compound tasks. Crashes are weaker evidence that the
grader checks the intended property.

**Open gaps.** The 54 unexplained survivors include guards that the data never exercises (for example
zero-norm document handling in `retrieval-drift`) and threshold-boundary behaviour in
`adversarial-grading`. We have not fixed them and list them in `results/validation/SUMMARY.md`.

## 6. Threats to validity

* **Mutation sample.** 339 mutants is a sample, and mutants of two references per task overlap.
* **Triage subjectivity.** Equivalence labels were assigned by the author. An independent reviewer could
  relabel some survivors as gaps. Reporting both the raw (68.2 %) and the adjusted (86.6 %) score is
  intended to bound this.
* **Mutation is local.** Single-token faults do not model a solver that submits a *different* but
  plausible design. The partial-fix candidates cover only three tasks.
* **Synthetic data.** All datasets are generated; transfer to real pipelines is not shown.
* **Task authorship.** One author wrote the bugs, references and graders, so the tasks may share blind
  spots. An independent solver study would address this. *[TODO]*
* **Contamination.** Tasks and graders are public. The private split covers seven of twelve tasks, and the
  canary string only helps against training-set inclusion by cooperating collectors.
* **Process isolation** is not a security sandbox.
* **Small scale and saturation.** Eight tasks cannot support fine-grained model rankings, and the agent
  study found a ceiling effect (Section 7).
* **Task statements carry hints.** Statements describe symptoms; `adversarial-grading`'s statement lists
  its requirements almost explicitly, so that task is closer to specification-following than to diagnosis.
* **One model family, one date, one prompt.** Both agents are Claude models, evaluated on a single day
  with one scaffold and development seeds.

## 7. LLM-agent evaluation

**Setup.** Two models from the same family, `claude-sonnet-5-5` and `claude-haiku-5-5`, run on all 10
tasks with 10 independent attempts per task (200 runs per condition), on 2026-12-09. The agent receives
the task statement, the workspace files and the public-test output; it returns complete replacement
files as JSON and may iterate up to 8 times, seeing the public-test output after each edit. Hidden
graders were never shown. Sampling temperature 1.0 (so attempts differ); other settings were defaults.
Grading used the isolated grader with the development seeds (not the private split). Intervals are 95 %
Wilson intervals over the 100 runs of a model. No run ended in an API or harness error. Raw records:
`results/agents/runs.jsonl`, `results/agents_generic/runs.jsonl` and `results/agents_generic_req/runs.jsonl`; `scripts/run_experiment.py`
regenerates them given an API key. Two conditions were run:

* **task**: the statement names the symptom (for example "the reported AUC is inflated").
* **generic** (symptom-free ablation): the title, the description and all workspace `.md` files are
  hidden, and the agent is only told that the code contains latent defects that hidden tests check.

**Results.**

| Condition | Agent | Pass rate (95 % CI) | Mean score | Mean tokens / run | Mean iterations |
|---|---|---|---|---|---|
| task | claude-haiku-5-5 | 99 / 100 (94.6 to 99.8 %) | 99.6 | 6,913 | 2.27 |
| task | claude-sonnet-5-5 | 99 / 100 (94.6 to 99.8 %) | 99.3 | 4,457 | 2.13 |
| generic | claude-haiku-5-5 | 87 / 100 (79.0 to 92.2 %) | 97.8 | 5,032 | 2.21 |
| generic | claude-sonnet-5-5 | 89 / 100 (81.4 to 93.7 %) | 99.4 | 3,935 | 2.07 |

A first, 8-task study (before the compound tasks were added) gave 159 of 160 passes, consistent with
the task-condition rows above. The reference "oracle" passes all twelve tasks and the unchanged workspace
(noop) fails all twelve.

Per task, in the task condition, all cells were 10/10 except `evaluation-compound` for Haiku (9/10, a
single miss) and `group-leakage` for Sonnet (9/10, a score-35 attempt that left row-level leakage in the
cross-validation). In the generic condition the differences are concentrated:

| Task (generic condition) | Haiku | Sonnet |
|---|---|---|
| adversarial-grading | 0 / 10 (mean 92.5) | 0 / 10 (mean 95.2) |
| train-serve-skew | 8 / 10 | 10 / 10 |
| gpu-optimization | 9 / 10 | 9 / 10 |
| all seven other tasks | 10 / 10 | 10 / 10 |

**Requirements-only condition on all tasks.** We then wrote a `generic_requirements` sentence for every task, stating
the contract the code must satisfy (taken from what each grader checks) but not the symptom, the location or the fix, and
re-ran all 10 tasks with the title, description and docs hidden (`--statement generic-req`, 10 attempts per model,
200 runs, no errors). Each model passed 92 of 100 (95 % CI 85.0 to 95.9 %). Per task, both models passed 10/10 on seven
tasks (including both compound tasks). The exceptions were `gpu-optimization` (Sonnet 8/10, Haiku 9/10) and
`adversarial-grading` (Sonnet 4/10, Haiku 3/10). Even given only a contract, then, nine of the ten tasks are close to
saturated for these two Claude models; the requirement sentences themselves partly restate what each grader tests, so this
condition is easier than a user would face with no specification, and the sentences were written by the author.

**An eleventh task, added after the main study.** To try to build a task that separates the Claude models, we added
`metrics-hardening` (seven independent probes). Its first statement left it unspecified whether a single-class input
should raise an error; Sonnet failed that one probe in 6 of 6 diagnosed runs and passed 2 of 10 overall. We judged this a
specification gap, not difficulty, so we stated the contract in the module docstring and discarded those 40 runs (kept in
`results/*/superseded_metrics_hardening_v0.jsonl`). With the clarified contract, Sonnet and Haiku passed 20 of 20 each
across the task and requirements-only conditions (so 40 of 40 together), while `gemini-3.5-flash-lite` passed 8 of 10.
The task passes the same audit as the others (3/3 partial fixes rejected, 40 mutants: 33 killed, 2 triaged, 5 unexplained), but it is also saturated for
Claude, so it adds a weaker-model separator, not a Claude one. Its Claude and flash-lite runs are in the same `runs.jsonl` files but are excluded from the pass-rate tables above.

**A twelfth task, built to be harder.** `event-features` is a six-module event-feature pipeline with six defects spread
across the files (timezone, replayed events, missing-amount sentinel, window anchor, future events, window boundary),
and a task statement that only says the features drift from a hand calculation. It is the first task in which a Claude
model is not near the ceiling. As with `metrics-hardening`, the first version left parts of the contract
unwritten (which users appear in the output, and what an undefined average is); Sonnet scored 6 of 10 and
Haiku 0 of 10 mostly because of those gaps, so we wrote them into `schema.py` and discarded those 70 runs (kept in
`results/*/superseded_event_features_v0.jsonl`). With the full contract: `claude-sonnet-5-5` passed 30 of 30
(10 each in the task, symptom-free and requirements-only conditions), `claude-haiku-5-5` 24 of 30 (task 6/10,
symptom-free 10/10, requirements-only 8/10; 95 % CI for the 30 runs 62.7 to 90.5 %), and `gemini-3.5-flash-lite`
2 of 10. The Haiku failures were repeatedly the same one: returning NaN instead of 0.0 for an average with no
recorded amounts, which the contract states. The symptom-free condition was not harder than the task condition for this task (Haiku 10/10 against 6/10), which we do not
explain; at 10 attempts per cell the cells are noisy. The task separates Haiku and the free model from Sonnet, but Sonnet still solves it
every time, so for the strongest model tested the benchmark remains saturated. The task passes the same audit
(3/3 partial fixes rejected, 45 mutants, 27 killed, 9 triaged as dead code in `solution-b`, 9 unexplained). Its runs
are excluded from the pass-rate tables above.

**Other model families (free tier, task condition only).** To test whether the tasks separate models at all, we
also ran models served through the Google Gemini API free tier: `gemini-3.5-flash-lite` (10 attempts per
task, 100 runs), and `gemma-4-31b-it`, an open-weight model (3 attempts per task plus two extra attempts
left from an interrupted run, 32 runs). `gemini-3.5-flash` was attempted, but the free tier allows only
20 requests per day for it, so just 2 completed runs exist and we draw no conclusion from them. Nine
runs that failed with rate-limit errors were recorded separately in `results/agents_other/api_errors.jsonl`
and are excluded from the counts, not scored as failures. The symptom-free condition was not run on
these models.

| Agent | Runs | Pass rate (95 % CI) | Mean score |
|---|---|---|---|
| gemini-3.5-flash-lite | 100 | 68 / 100 (58.3 to 76.3 %) | 87.4 |
| gemma-4-31b-it | 32 | 25 / 32 (61.2 to 89.0 %) | 84.2 |

For `gemini-3.5-flash-lite` the failures are concentrated and repeatable: `model-serving` 0/10 (all ten
runs scored 85, losing only the `schema_robustness` component), `evaluation-compound` 0/10 (all ten scored
45, the same as the unchanged workspace, failing `group_disjoint` and `honest_estimate`), and
`adversarial-grading` 0/10; it passed 10/10 on `feature-leakage`, `preprocessing-leakage`,
`group-leakage`, `retrieval-drift` and `train-serve-skew`, and 9/10 on `gpu-optimization` and
`serving-compound`. `gemma-4-31b-it` failed at least once on `adversarial-grading`, `evaluation-compound`,
`feature-leakage`, `model-serving` and `retrieval-drift`, with small per-task counts (2 to 4 runs). This
shows the tasks and graders can separate a weaker model from the Claude models that scored 99 %: the
benchmark is not intrinsically unsolvable-or-trivial, it is saturated for the strongest models we could
afford. It is one model family accessed through one API, with temperature 1.0 and a single prompt format,
so it should not be read as a ranking of providers; a Gemini-vs-Claude comparison would need matched
settings and more attempts.

**Interpretation.** (i) The benchmark is still essentially saturated in the task and requirements-only conditions, including for
the two three-defect compound tasks (39 of 40 attempts passed), so adding defects did not make these
tasks hard for these models. (ii) Hiding the symptom did not either: the two compound tasks, which
require locating three separate defects in three files without being told what is wrong, were solved
40 of 40 times (20 per task). Taken together these are evidence against the explanation that symptom hints alone
made the tasks easy; they are compatible with the models recognising common leakage and train/serve
patterns, which we cannot rule out. (iii) The one large effect, `adversarial-grading` at 0 of 20, is not clean evidence of difficulty. In
all 20 of those runs the score was 92.5 to 97.5 and the only component that lost points was `adversarial`
(one to three of its probes). We diagnosed this with `scripts/diagnose_task.py`. The unchanged workspace
already scores 92.5 and fails exactly three probes: the evaluator accepts a memorised-lookup model, a
constant predictor, and an order-dependent model. Everything else it passes. So the Claude runs that
scored 92.5 to 97.5 fixed at most some of those three. We then re-ran Claude in the symptom-free condition with failure messages recorded
(6 attempts each, separate from the 200 runs above). `claude-sonnet-5-5` passed 0 of 6: in all six it
fixed the order-dependence probe, but it still accepted a constant predictor in 6 of 6 and a memorised
lookup in 5 of 6. `claude-haiku-5-5` passed 0 of 6 and failed all three probes in all six attempts, a score
identical to the unchanged workspace, so it made no effective progress. As a free proxy, `gemini-3.5-flash-lite`
(8 attempts) also scored exactly 92.5 every time. What the generic statement withholds is *which threats the
evaluator must detect* (memorisation, constant output, order dependence): that list appears only in the
task README, and the visible code, which computes plain accuracy, gives no signal of it. The failing probes are therefore exactly the unstated ones. To test whether stating them is enough, we added a
`generic_requirements` sentence to this task that lists the threats the evaluator must reject (without saying where or how to fix them) and re-ran
the symptom-free condition with it (`--statement generic-req`, 10 attempts per model). Pass rates became 4/10 for
`claude-sonnet-5-5` and 3/10 for `claude-haiku-5-5` (7/20 together, 95 % CI 18.1 to 56.7 %), against 0/20 without the sentence and 20/20 with
the full README. So the task is neither saturated nor impossible once the requirement is stated: with the threats named but the
README's more detailed guidance (calibrated metrics, invariance checks) still hidden, Claude solves it about a third of the time. This is the only
cell in our study where the two Claude models do not pass nearly everything, which makes `adversarial-grading` the most useful task here for ranking
models, and is a result about one task, not the benchmark. Because the README of `adversarial-grading` and `gpu-optimization` restates their requirements,
we hid workspace documentation in the generic condition, and an earlier partial run in which it was
not hidden was discarded. The weaker-model results above show separation, but they cover one additional family only.

**What would make the benchmark discriminative.** Tasks where the correct fix is a trade-off rather than a
bug; much larger multi-file codebases; defects whose detection needs running the code (profiling,
data inspection) rather than reading it; and evaluating more weaker or non-Claude models with matched settings (we have only the free-tier Gemini-family runs above). We have not built
or tested the other items.

## 8. Limitations and future work

Key limitations are those in Section 6. Planned: harder task variants of the kinds listed in Section 7; extending requirement-stating (`generic-req`) to the other tasks; more model families with matched settings; independent triage of survivors; fixing the 54 open gaps; a human solver baseline;
extending the private split to all tasks; testing Docker isolation; and tasks for temporal-split leakage
and calibration drift.

## 9. Reproducibility

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"
python scripts/generate_all_data.py
pytest -q tests
python -m validation.run_validation --mutants 40 --workers 2
python -m validation.make_triage && python -m validation.summarize
ANTHROPIC_API_KEY=... python scripts/run_experiment.py --models claude-sonnet-5-5 claude-haiku-5-5 --attempts 10
```

Raw per-candidate outcomes are in `results/validation/*.json`; the summary is
`results/validation/SUMMARY.md`.

## References

* Chan, J. S., Chowdhury, N., Jaffe, O., Aung, J., Sherburn, D., Mays, E., Starace, G., Liu, K., Maksin, L.,
  Patwardhan, T., Weng, L., Madry, A. (2025). MLE-bench: Evaluating Machine Learning Agents on Machine
  Learning Engineering. ICLR 2025. arXiv:2410.07095.
* DeMillo, R. A., Lipton, R. J., Sayward, F. G. (1978). Hints on test data selection: Help for the
  practicing programmer. IEEE Computer 11(4), 34-41.
* Huang, Q., Vora, J., Liang, P., Leskovec, J. (2024). MLAgentBench: Evaluating Language Agents on Machine
  Learning Experimentation. ICML 2024 (PMLR 235). arXiv:2310.03302.
* Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., Narasimhan, K. (2024). SWE-bench: Can
  Language Models Resolve Real-World GitHub Issues? ICLR 2024. arXiv:2310.06770.
* Kapoor, S., Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based
  science. Patterns 4(9), 100804. doi:10.1016/j.patter.2023.100804.
* Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. Journal of
  the American Statistical Association 22(158), 209-212.
* Yu, B., Zhu, Y., He, P., Kang, D. (2025). UTBoost: Rigorous Evaluation of Coding Agents on SWE-Bench.
  ACL 2025 (Long Papers). arXiv:2506.09289.
* Establishing Best Practices for Building Rigorous Agentic Benchmarks (2025). arXiv:2507.02825.
  *[TODO: add authors from the arXiv listing.]*
