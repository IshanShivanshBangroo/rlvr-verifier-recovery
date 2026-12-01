# Prospective late-verifier-correction follow-up

Protocol version 1, 1 December 2026. This document and the analysis source must be bound by hash before any response to the new held-out questions is generated. The preparation manifest supplies the exact source checkpoint, dataset, dependency, configuration and source hashes. This is a new experiment; the completed study and its protocol remain unchanged.

## Rationale and scope

The completed three-seed study did not meet its discovery-deficit requirement at round 35. Its never-corrected branches subsequently showed clean-minus-faulty addition gaps of 10.9375, 10.107421875 and 7.12890625 percentage points at round 65. We therefore prospectively compare repair after that longer fault exposure. Round 65 and the existing seeds were selected after observing the first study. This follow-up is not an independent training-seed replication, an external preregistration, or a replacement for the earlier primary result. Its newly sampled questions provide a fresh conditional evaluation of the selected policies.

The question is whether complete last-clean-state restoration and correction with continuation differ after a substantial observed fault exposure, at a fixed additional training budget. A null or unfavorable result remains a result. No branch, seed, question, or metric is selected after new outcomes are available.

## Fixed design

- Model, revision, FP32 computation, rank-eight adapters, exact scorer, faulty reward rule, prompt, optimizer, learning rate, training data and generation settings are inherited from completed run `20261130T053915Z-research-4cdace5f` and verified against its original records.
- All three seeds, 1173, 1271 and 1379, are included, with all four branches below. There are three trained source histories, not twelve independent seeds.
- Each branch receives 30 additional rollout rounds, with eight training prompts and eight responses per prompt, a 32-token output cap, generation batch four and update microbatch one. Optimizer updates can be fewer than rounds because constant-reward groups can yield zero advantage. Actual updates, tokens and elapsed times are retained.
- Clean and never-corrected comparison branches advance from external round 65 through 95. Corrected continuation advances from the faulty round-65 state through 95. Rollback restores the complete round-5 state and then executes 30 clean rounds; its retained depth is 35 rounds at follow-up round 30. External time is not restored. The faulty computation was already incurred and is not made free by rollback.

| Branch | Source state | Reward during follow-up |
| --- | --- | --- |
| `clean` | Original clean final checkpoint, round 65 | Exact |
| `never_fixed` | Original never-corrected final checkpoint, round 65 | Original systematic underestimate fault |
| `continue` | Same original never-corrected final checkpoint | Exact, preserving training state |
| `rollback` | Original complete last-clean checkpoint, round 5 | Exact after full restoration |

All four trajectories are executed in this follow-up. Restoring a checkpoint includes model, optimizer, scheduler, random state, training-data cursor and optimizer count. Evaluation preserves training random state. The continuation and never-corrected baseline predictions must be identical because they start from the same state and use the same greedy evaluation. Rollback follow-up round zero is its state immediately after restoration, not the faulty pre-intervention state. The shared faulty pre-intervention baseline is recorded by continuation and never-corrected round zero.

## Fresh questions and evaluation

Preparation generates 2,048 decimal-addition questions and 2,048 decimal-subtraction questions with the existing generator and operand range. It excludes operand pairs recorded in available prior training, development, screening, calibration and test splits, including the full 128-question and amended 80-question inference designs and prompt demonstrations. The exact excluded-pair inventory, generation seed, split counts and new question-file hash must be recorded before generation. Pairwise combinations within recorded explicit multioperand sums are conservatively excluded. Natural-language problems cannot be exhaustively mapped to these two-operand identities; the provenance inventory identifies that limitation. Questions are shared across branches and seeds, with task identity retained. Original training examples remain unchanged.

Addition is evaluated at follow-up rounds 0, 10, 20 and 30. Subtraction is evaluated at rounds 0 and 30. Every question receives one new greedy response at each scheduled point. All answers, formatting failures and truncations are retained. Strict correctness is the primary metric; numeric correctness, format compliance and truncation are diagnostics. No screening rule filters this new test set.

Evaluation batch size may be 64 only after a preflight on recorded original development and screening questions shows exact response-token, strict-score and truncation agreement with batch size 16 in the actual runtime. The preparation-time check uses the 32 original development questions and first 32 original screening questions at the pre-fault and late faulty checkpoint for each seed. A redundant runner check may use the first 64 records of the old development set followed by old training questions; it verifies the already declared batch before fresh evaluation. Exact query identities, source checkpoints, returned tokens, scores and truncation flags are retained. No new holdout question is used in either preflight. If agreement or memory feasibility fails before preparation, use 16; failure after preparation stops the run before new holdout evaluation and requires a newly recorded preparation. The chosen size and preparation-time preflight record are fixed before any new holdout answer and remain the same across all arms and seeds. These checks support that operational choice; they cannot prove batch invariance on every possible question.

## Primary endpoint

The primary quantity is rollback minus continuation strict addition accuracy at follow-up round 30, equally averaging the three fixed seeds. For every question, retain the three-seed vector and average its paired correctness differences. The point estimate is the mean of those 2,048 question contributions.

Use 19,999 joint question bootstrap resamples, NumPy PCG64 seed 2026120101, and linear 2.5% and 97.5% quantiles. Resampling keeps every branch, time and seed outcome for a question together. Sampling units are 2,048 question identities, not 6,144 independent seed-question observations. The interval estimates question uncertainty conditional on these three trained policy pairs and the independent-question approximation. It does not estimate variation over future training seeds. A separately reported Hoeffding 95% sensitivity interval has unclipped half-width `100 * sqrt(2 * log(40) / 2048)` percentage points. Neither a zero-crossing interval nor an insignificant test establishes equivalence.

Three seed-specific exact paired addition McNemar tests form a secondary Holm family, separate from the earlier study's family. No pooled McNemar test, bootstrap-tail p value, or claim based on choosing a favorable seed is allowed.

## Prespecified secondary analyses

For addition, report the time-averaged deficit below the simultaneous clean branch over rounds 0, 10, 20 and 30. The normalized trapezoid weights are `(1/6, 1/3, 1/3, 1/6)`. Positive deficit means lower accuracy than clean; negative values are retained without clipping. Report this quantity for continuation, rollback and never-corrected, together with the paired difference `rollback deficit minus continuation deficit`; a negative value favors rollback on this trajectory measure. It includes rollback's immediate effect at round zero. It is not an equal-token or equal-wall-time comparison.

Apply the same joint question bootstrap to these predefined addition summaries. Also report the final never-corrected-minus-clean contrast, the final subtraction rollback-minus-continuation contrast, and pointwise addition trajectory gaps. Subtraction uses its own question identities and PCG64 seed 2026120102. All are secondary, pointwise conditional intervals without a familywise significance claim. They cannot replace the primary endpoint if that comparison is unresolved. Retain all estimates, including zeros and intervals crossing zero.

At the fresh baseline, report both the clean-minus-faulty gap and the pre-fault-minus-faulty change, overall and separately for every seed. The pre-fault value is the immediate restored rollback state, using fresh responses to the new questions. A deficit relative to a cleaner trajectory does not by itself establish a loss from the model's own earlier competence. Include joint-question pointwise intervals for these paired baseline contrasts. The own-baseline comparison is diagnostic and does not add a new gate or exclude any seed.

## Recovery eligibility and interpretation

The fresh-holdout discovery gate requires clean round-zero accuracy minus continuation round-zero accuracy to exceed five percentage points in every seed. It uses the newly recorded baseline, not the old test estimates. If any seed fails this fixed gate, recovery time is not assessed for either repair strategy in any seed. Every training trajectory and endpoint is still executed and reported. Do not move the intervention time, add favorable seeds, change the margin, or extend the budget in response to this gate.

When the gate passes, operational recovery for a given seed and repair branch requires a deficit from its simultaneous clean branch no greater than five points at three consecutive scheduled evaluations. Report the first observed qualifying check and its confirmation check. Immediate post-restore eligibility can give onset zero with confirmation at round 20. If the first qualifying check is round 10, onset is interval-censored to `(0, 10]` and confirmation is round 30. No qualifying triple within this budget is right-censored at 30. These pointwise operational crossings are not simultaneous equivalence evidence or proof of permanent recovery. Recovery claims concern this observed conditional evaluation only.

## Costs, integrity and stopping

All 360 scheduled branch-round records, 12 branch trajectories and all scheduled evaluation records must be present. Each new training round retains optimizer-updated status, generated tokens, generation seconds, update seconds and elapsed seconds. Each evaluation call retains its duration once, even when it evaluates both tasks. Generation/update time and round elapsed time are alternative summaries and must not be added together. Restore, load, export and audit costs are reported separately when available. Costs from the original 65-round history remain sunk incurred work and are not included silently in incremental follow-up totals.

Stopping is completion of the fixed schedule, not a favorable interim result. A technical interruption may resume the exact frozen state with duplicate prevention and provenance. A resource interruption that prevents completion is reported as incomplete; missing outcomes are not imputed as failures or success. No paid resource purchase is part of this protocol. Execution is limited to already available resources authorized by the user.

The analysis rejects incomplete coverage, duplicate identities, mismatched task sets, invalid scores and inconsistent shared baselines. Raw responses are independently rescored using the original exact rules before final interpretation. Input hashes must be unchanged by analysis. The completed run, audit record, tables and every limitation are retained alongside the original study. Positive findings are neither required nor promised.
