# Conditional T4 recovery study: primary inference protocol

This protocol specifies an unrun study. It creates no empirical result and claims no external preregistration. Freeze this document, the analysis implementation and the configuration before starting the new study. Proceed only if the complete two-seed T4 qualification passes every declared gate and its independent audits. A failed qualification remains a result; it must not be relabeled as a confirmatory recovery experiment.

## Question and fixed design

After a documented verifier-induced performance deficit, does restoring the complete pre-fault training state give higher final held-out accuracy than correcting the verifier while keeping the learned state? The comparison concerns the complete rollback strategy, including restored optimizer, scheduler, random state and data cursor. It does not isolate individual state components.

Use the pinned Qwen2.5-0.5B-Instruct model and scientific settings in `configs/research_t4_qualified_2048_template.json`: seeds 1173, 1271 and 1379; split seed 871032; LoRA rank 8; eight questions with eight sampled responses per training round; 32-token caps; five clean-prefix, 30 fault and 30 post-discovery rounds. Retain all five conditions: clean, never fixed, verifier correction (`continue`), full-state rollback and random control. All post-discovery budgets are 30 rollout rounds. Report tokens, optimizer updates and measured times separately; these budgets are not equal token or wall-time budgets.

Restoring the complete round-5 state, including RNG and data cursor, should replay the clean trajectory from round 5 to round 35. If GPU replay is exact, rollback at external round 65 should match the scientific training state and greedy predictions of the clean control at round 35; verify that identity directly. Rollback retains this 35-round clean trajectory, while correction retains its full 65-round history, including 30 faulty rounds. Both strategies receive 30 post-discovery rounds, but this does not equalize their cumulative training experience. Account for the already incurred fault-window computation and the restore and replay costs. The endpoint comparison evaluates these complete strategies; it does not isolate resetting weights or optimizer state.

Freeze 2,048 unique addition and 2,048 unique subtraction questions. Share the same questions across the three seeds and every branch. Exclude all previous development and calibration operand pairs before inference. Each endpoint uses one new greedy response per question. It is greedy strict accuracy, not pass@8. Screening uses separate questions and responses and never changes the primary test set.

## Exactly one primary estimand

At external round 65, after 30 post-discovery rounds, let `Y_R,s,i` be the binary strict correctness of rollback for training seed `s` and addition question `i`; let `Y_C,s,i` be the corresponding verifier-correction score. Strict correctness requires exact numerical correctness, the required final-answer format and completion without truncation.

```text
d_s,i = Y_R,s,i - Y_C,s,i
D_i = (d_1173,i + d_1271,i + d_1379,i) / 3
theta_hat = (1 / 2048) * sum_i D_i
```

The population estimand is the expected `D_i` for a question drawn from the specified addition generator, conditional on these three trained policy pairs. Positive values favor rollback. Report the estimate in percentage points, both branches' accuracies and every seed-specific effect. The three seeds receive equal weight. There are 2,048 question sampling units, not 6,144 independent observations. This estimand does not describe the expected result for a newly trained seed, another model or another task family.

## Primary uncertainty calculation

Use 19,999 nonparametric bootstrap resamples with replacement, each containing 2,048 question IDs. For every drawn ID retain its full three-seed vector and both paired branches. Averaging the three seed differences for each question before resampling is algebraically equivalent. Sort question IDs and use fixed seed-column order 1173, 1271, 1379.

Freeze NumPy `Generator(PCG64)` seed 87103265. Report the 2.5th and 97.5th percentiles using NumPy's `method="linear"` quantiles. Record the installed NumPy and SciPy versions. This is a 95% interval for question-sampling uncertainty conditional on the trained policies. Its coverage is an approximation under independent sampling from the specified task distribution. Unique operand-pair sampling is treated as an independent-problem approximation to that generator; the bootstrap does not account for uncertainty over model families or training randomness.

Do not resample seeds independently, pool seed/question rows, or obtain a bootstrap p value by counting uncentered replicates on the opposite side of zero. The primary inference is the prespecified estimate and interval; no primary hypothesis-test p value is manufactured. An interval entirely above zero supports a positive conditional endpoint difference under this analysis. It does not alone establish recovery or a practically important advantage. Report the actual interval width and its position relative to the five-point scale without changing the sample size after inspecting outcomes.

The conservative sample-size rationale is in `CONFIRMATORY_PRECISION.md`. Since `D_i` lies in [-1,1], its variance is at most one. The normal planning calculation requires 1,537 questions for a five-point half-width and motivates choosing 2,048. It does not guarantee the realized interval's width or coverage.

## Degenerate intervals and a prespecified sensitivity bound

A bootstrap interval can have zero width when every observed `D_i` is identical. This can occur when seed-specific effects cancel on each question, even though individual seeds disagree. Record the number of questions with any seedwise discordance, the number with exact cancellation, and whether the per-question mean is constant. A zero-width empirical interval alone is not evidence of population equivalence.

Always also report a separate distribution-free Hoeffding sensitivity interval, clipped to [-1,1]:

```text
theta_hat +/- sqrt(2 * log(2 / 0.05) / 2048)
```

Its untruncated half-width is approximately 6.00 percentage points. It uses independence and the known [-1,1] range, remains nonzero in a degenerate sample and is deliberately conservative. It does not replace the primary percentile interval. Neither interval includes uncertainty over training seeds. If their qualitative conclusions differ, report that sensitivity directly.

For an individual seed with zero binary correctness discordance, additionally report the exact one-sided 95% upper bound `1 - 0.05^(1/2048)` on the population discordance probability, approximately 0.1462%. This assumes independent identically distributed question outcomes and applies only to that seed's actual zero-discordance event. It is not attached to cross-seed cancellation, is not an accuracy-difference interval and has no simultaneous coverage claim across seeds.

## Secondary and exploratory analyses

The three addition seed-specific rollback-versus-correction comparisons form one secondary testing family. For each seed, report both-correct, rollback-only-correct, correction-only-correct and both-wrong counts. Apply the exact two-sided McNemar test, implemented as a binomial test with probability 0.5 conditional on the number of discordant pairs. Use p=1 when there are no discordant pairs; that convention is not evidence of equivalence. Apply Holm adjustment across exactly these three p values at familywise alpha 0.05. Holm remains valid when questions are shared across seeds. This secondary family does not form a joint error-controlled family with the primary interval.

Subtraction is the prespecified adjacent-task exploratory outcome. Repeat the joint question bootstrap and show each seed's exact McNemar p value, explicitly unadjusted and exploratory. Do not use a favorable subtraction result to replace the addition endpoint. Final rollback, correction, never-fixed and random gaps against clean are exploratory supporting comparisons. Their intervals are pointwise, not simultaneous.

Report exact strict, numerical, format-compliance and truncation counts and rates for all five branches, every seed and both tasks. For rollback minus correction, provide exploratory joint-bootstrap differences for the numerical, format and truncation metrics, using the same common-question resampling rule. The numerical diagnostic still requires a parseable exact numeric final line and no truncation; it relaxes the required answer marker, not arbitrary semantic correctness. Format compliance is reported separately even for a truncated response. Positive truncation differences are unfavorable, unlike positive accuracy differences.

The random control matches the number of false rewards to its systematic counterfactual on its own current responses. Once policies differ, exposure counts across arms need not match. Report realized eligible errors, false rewards, mixed groups and actual random-placement opportunities for each trajectory. Dynamic arm differences cannot isolate reward placement alone.

## Interpretation of regression and recovery

Qualification eligibility is not proof of population regression. Show the new study's own pre-fault and discovery outcomes alongside clean training. A clean-versus-faulty gap can represent slower improvement. Use capability-regression language only when the faulty trajectory loses independently measured pre-fault competence and numerical diagnostics support that interpretation.

The endpoint analysis does not automatically declare recovery time. Retain complete trajectories and the previously specified operational criterion of at most a five-point gap from clean at three consecutive scheduled checkpoints. Point-estimate satisfaction is descriptive unless the separate trajectory analysis supports that margin with an explicitly stated uncertainty procedure. Do not select a favorable checkpoint as the primary endpoint. Failure to recover within the fixed window is right-censoring. No significant difference does not establish equivalence.

A positive primary difference means higher strict endpoint accuracy for rollback at this fixed round budget, conditional on these policy pairs. A narrow null estimate may bound a difference in this setting. Neither result alone proves broad robustness, superiority across training seeds, spread across general capabilities or publishability. No seed or question may be removed because of its result.

## Completion, provenance and execution

Use `scripts/prepare_qualified_research.py` with this document as `--protocol`. Require all stronger qualification gates and the unchanged legacy gate, retain the byte-preserving calibration compatibility receipt, and bind the fresh data and scientific source hashes. The guarded preparation must be ready before training. Preserve failed attempts. The template, protocol and these analysis sources must remain fixed before the new model outputs exist.

The primary analyzer accepts only the complete prescribed research run, with all three seeds, all five branches and every frozen endpoint question. It checks the guarded preparation, configuration and bound split hashes, verifies the complete local/frozen/run scientific source identity, runs the complete inventory/lineage audit and independently rescored raw-output audit, then validates endpoint problem identities and recomputes scores. Recorded model metadata must identify the pinned model, CUDA, FP32 and T4 hardware. Missing or duplicate records fail the analysis. Do not impute, silently drop a question, substitute another seed or report partial results as this primary analysis.

After the run and its guarded preparation exist, execute:

```bash
python scripts/analyze_confirmatory_primary.py \
  --run PATH_TO_COMPLETED_RESEARCH_RUN \
  --preparation PATH_TO_READY_GUARDED_PREPARATION \
  --out results/confirmatory_primary_UNIQUE_RUN_ID
```

The destination must be new and outside both immutable input directories. Outputs are `primary_analysis.json`, `per_seed_endpoint_tests.csv`, `branch_diagnostics.csv` and `PRIMARY_RESULTS.md`. They contain actual results only when a qualifying completed run is supplied. Unit-test examples are artificial fixtures and are never experimental evidence. No model calls or training updates are made by this analysis.

The following dependency hashes are part of this protocol and are checked at analysis time:

```text
primary_analysis_script_sha256: 1642c74bb6fb3ed7a3b66ae24f3db3c38b8d88d040daf6a7c89cf1ae345b49c1
independent_scorer_sha256: c96281702332681d35f9c5d65a8a061d97eb9aba178083b1e1434628ef8f2163
inventory_auditor_sha256: 39487d27f91344431865b13b2fad65ec37833f864c0d6aad4011f3b9a6d764f0
```
