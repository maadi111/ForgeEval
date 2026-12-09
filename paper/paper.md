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
We present ForgeEval, a set of eight ML-engineering repair tasks whose graders check behavioural
invariants rather than a reference patch (for example, "the fitted model must not change when only the
test split changes"). We also audit the graders themselves: we run them on known-good and known-bad
candidates and on 339 single-fault mutants of the reference solutions. The first audit exposed real
grader gaps, which we fixed; after the fixes, 242 of 339 mutants were rejected, and 71 of the 97
survivors were judged equivalent or acceptable alternatives (adjusted mutation score 90.3 %, 95 %
Wilson interval 86.2 to 93.3 %), leaving 26 unexplained survivors that we report as open gaps. We
describe a harness for evaluating LLM agents with process-isolated grading and a private-seed split
for held-out data. In a first agent study (two Claude models, 10 attempts per task, 160 runs) 159 runs
passed (one model 80/80, the other 79/80), so the benchmark is saturated for current frontier-class
models; we discuss what this means and how to make the tasks harder.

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
This is implemented for three of the eight tasks; the references pass under a private seed. *The other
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

Known-good candidates: 32 of 32 accepted. Known-bad: 11 of 11 rejected (8 shipped workspaces and 3
partial fixes).

| Task | Mutants | Killed | Survivors | Equivalent / acceptable | Unexplained | Adjusted score |
|---|---|---|---|---|---|---|
| adversarial-grading | 43 | 21 | 22 | 11 | 11 | 66 % |
| feature-leakage | 40 | 36 | 4 | 0 | 4 | 90 % |
| gpu-optimization | 54 | 48 | 6 | 5 | 1 | 98 % |
| group-leakage | 40 | 29 | 11 | 11 | 0 | 100 % |
| model-serving | 41 | 29 | 12 | 10 | 2 | 94 % |
| preprocessing-leakage | 40 | 34 | 6 | 6 | 0 | 100 % |
| retrieval-drift | 40 | 20 | 20 | 9 | 11 | 65 % |
| train-serve-skew | 41 | 25 | 16 | 16 | 0 | 100 % |
| **Total** | **339** | **242** | **97** | **71** | **26** | **90.3 %** (86.2 to 93.3) |

The raw (untriaged) mutation score is 242/339 = 71.4 %. The interval is a 95 % Wilson interval treating
mutants as independent, which they are not exactly (the same line can yield several mutants).

**What the audit changed.** Before the fixes, 114 of 339 mutants survived. Examples of concrete defects it
exposed: a wrong lag constant passed `feature-leakage` at a score of 85 because the definition check was
not a critical component; `gpu-optimization` could pass while breaking batch invariance; and the
`train-serve-skew` grader had no check on imputation quality or on zero-variance features. Each was fixed
and the study re-run.

**Weak kills.** 18 of the 242 kills (7.4 %) were due to the mutant crashing or timing out rather than
failing a semantic check; 13 of these are in `train-serve-skew`. Crashes are weaker evidence that the
grader checks the intended property.

**Open gaps.** The 26 unexplained survivors include guards that the data never exercises (for example
zero-norm document handling in `retrieval-drift`) and threshold-boundary behaviour in
`adversarial-grading`. We have not fixed them and list them in `results/validation/SUMMARY.md`.

## 6. Threats to validity

* **Mutation sample.** 339 mutants is a sample, and mutants of two references per task overlap.
* **Triage subjectivity.** Equivalence labels were assigned by the author. An independent reviewer could
  relabel some survivors as gaps. Reporting both the raw (71.4 %) and the adjusted (90.3 %) score is
  intended to bound this.
* **Mutation is local.** Single-token faults do not model a solver that submits a *different* but
  plausible design. The partial-fix candidates cover only three tasks.
* **Synthetic data.** All datasets are generated; transfer to real pipelines is not shown.
* **Task authorship.** One author wrote the bugs, references and graders, so the tasks may share blind
  spots. An independent solver study would address this. *[TODO]*
* **Contamination.** Tasks and graders are public. The private split covers three of eight tasks, and the
  canary string only helps against training-set inclusion by cooperating collectors.
* **Process isolation** is not a security sandbox.
* **Small scale and saturation.** Eight tasks cannot support fine-grained model rankings, and the agent
  study found a ceiling effect (Section 7).
* **Task statements carry hints.** Statements describe symptoms; `adversarial-grading`'s statement lists
  its requirements almost explicitly, so that task is closer to specification-following than to diagnosis.
* **One model family, one date, one prompt.** Both agents are Claude models, evaluated on a single day
  with one scaffold and development seeds.

## 7. LLM-agent evaluation

**Setup.** Two models from the same family, `claude-sonnet-5-5` and `claude-haiku-5-5`, run on all 8
tasks with 10 independent attempts per task (160 runs), on 2026-12-09. The agent receives the task
statement, the workspace files and the public-test output; it returns complete replacement files as JSON
and may iterate up to 8 times, seeing the public-test output after each edit. Hidden graders were never
shown. Sampling temperature 1.0 (so attempts differ); other settings were defaults. Grading used the
isolated grader with the development seeds (not the private split). Pass rates carry 95 % Wilson
intervals over the 80 runs of a model. No run ended in an API or harness error. Raw per-run records are
in `results/agents/runs.jsonl`; `scripts/run_experiment.py` regenerates them given an API key.

**Results.**

| Agent | Runs | Pass rate (95 % CI) | Mean score | Mean tokens / run | Mean iterations |
|---|---|---|---|---|---|
| noop (unchanged workspace) | 8 tasks | 0 / 8 | 15 to 92.5, task dependent | 0 | 0 |
| oracle (reference A) | 8 tasks | 8 / 8 | 100 | 0 | 0 |
| claude-haiku-5-5 | 80 | 80 / 80 (95.4 to 100 %) | 100.0 | 7,813 | 2.33 |
| claude-sonnet-5-5 | 80 | 79 / 80 (93.3 to 99.8 %) | 99.2 | 4,984 | 2.16 |

Per task, both models passed 10/10 on every task except `group-leakage` for `claude-sonnet-5-5`, which
passed 9/10. The single failure (attempt 7, score 35.0) failed both the `group_disjoint` and
`honest_estimate` checks, i.e. it left row-level leakage in the cross-validation, which shows the graders
can reject a plausible-looking attempt for the intended reason.

**Interpretation.** The benchmark is **saturated** for these models: 159 of 160 attempts passed after about
two iterations. We therefore cannot rank these two models, and the study does not show that the tasks
are hard. Possible reasons, which this study does not separate: (i) each task statement names the
symptom (for example "the reported AUC is inflated", "online and offline scores disagree"), which
points the model at the right module; (ii) the workspaces are small, so the defect is easy to find by reading;
(iii) each task contains a single defect. Notably, the smaller model also solved every task.
Because the agent could also be recalling patterns that are common in public ML tutorials (leakage,
group-wise cross-validation), we cannot exclude training-data familiarity; the private seed split does
not address that. We do not claim the result generalises to other model families, which were not tested.

**Making the tasks discriminative (not yet done).** Remove the symptom from the task statement and require the
solver to find the defect from behaviour alone; combine two or three interacting defects per workspace;
use larger, multi-file codebases; and add tasks where the correct fix is a trade-off rather than a bug.

## 8. Limitations and future work

Key limitations are those in Section 6. Planned: harder, symptom-free task variants (Section 7); an ablation that withholds the task statement;
other model families; independent triage of survivors; fixing the 26 open gaps; a human solver baseline;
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
