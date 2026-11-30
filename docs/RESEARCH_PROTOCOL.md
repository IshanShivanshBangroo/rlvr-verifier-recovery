# Research protocol

Status: development draft, 29 November 2026. This is not a preregistration. Development results may inform the final settings, and every such decision must be recorded before confirmatory execution. The full GPU experiment matrix remains pending until its runs and evidence files are complete.

## Question and scope

After training with a systematic false-positive verifier, is it better to correct the verifier and continue from the affected policy, or restore the last clean training state and retrain? Persistence and this recovery comparison are primary. Accuracy on a neighboring task is the secondary spread measure. Repair-time sweeps and explanations of internal mechanisms are outside the current core study.

The submitted midterm contains real model inference and comparisons of rewards on saved outputs. It does not establish training-induced capability regression or recovery. The new experiments must update model parameters before they can address those outcomes.

## Evidence levels

| Evidence | What it can support |
| --- | --- |
| Software tests, including constructed inputs | Correct behavior of the tested parser, reward assignment, objective, or state handling. Test inputs are not model experiment results. |
| Archived midterm inference and rescoring | Model responses under that historical protocol and effects of alternative scores on those same responses. No policy-change claim. |
| Development inference | Feasibility, prompt compliance, and selection of settings. These prompts cannot become a fresh confirmatory test set. |
| Development training | Exploratory estimates for the tested settings. These may inform a later frozen protocol and cannot serve as its independent confirmation. |
| Integration or benchmark training | Actual execution of parameter updates, checkpoint handling, runtime, and memory. Short engineering runs do not by themselves establish a research effect. |
| Frozen-protocol training comparison | Estimates for the completed models, tasks, training seeds, and budgets, subject to the gates and limitations below. |

## Tasks and separation

The current task generator creates exact two-term decimal addition for training and separate development, screening, and test sets. Decimal subtraction is the neighboring evaluation task and never receives a training reward. Unordered operand pairs are disjoint across splits; individual numbers may recur. All gold answers are calculated with decimal arithmetic.

The few-shot prompt includes fixed addition and subtraction demonstrations. Therefore, the neighboring task is untrained by the reward process, but is not absent from the prompt or necessarily absent from pretraining. The final report must retain that distinction.

Freeze the prompt, parser, numerical fault, model revisions, generation limits, split hashes, evaluation schedule, and training hyperparameters before confirmatory runs. Reserve at least 200 test problems per task. This minimum is a practical floor, not a guarantee of five-percentage-point precision. Check expected interval width on development data and increase the test set if needed.

Select the reliable set before any policy update using separate screening responses. The proposed rule is at least seven correct responses among eight samples. Subsequent evaluation uses fresh generations of the selected prompts. Report the number selected and their independently measured initial performance. Selection is noisy; a lower later score alone is insufficient evidence of regression. Compare the same set with the paired clean trajectory. An empty or very small reliable set cannot support a reliable-set conclusion.

## Scoring

The reference evaluator requires one final line with a single literal `####` marker followed by a finite decimal number, exact equality to the reference, and completion without truncation. Parser version `decimal-final-v2` accepts ordinary forms such as `.5` and `5.` and correctly grouped thousands separators. It rejects duplicate answer markers, trailing units, fractions, and scientific notation. Its source and tests define the complete grammar.

Keep the midterm parser and saved scores unchanged. The new parser is a declared protocol change. The diagnostic numerical score also accepts a completely numeric last line without the marker; it does not search prose for a convenient matching number. A response expressed only in prose can remain unassessed numerically.

The systematic verifier preserves every correct reward. It additionally rewards a parsed, non-truncated wrong answer satisfying

\[
-0.10 \leq (\hat y-y)/|y| < 0,
\]

with exact checking when the reference is zero. Formatting and completion failures receive zero under every training condition.

The random control calculates how many wrong responses the systematic rule would accept on its own current batch. It places that same number of false rewards uniformly without replacement among its eligible wrong responses. It preserves all correct rewards. This matches the counterfactual count within that batch. It does not guarantee the same realized error count, positive reward, or output distribution as a different policy branch. Record both the actual and counterfactual counts every round. Also record whether a batch offers any alternative placement: if E is its eligible-wrong count and K its false-reward count, choices exist only when 0 < K < E. A random control with no such batches, or with no realized assignment differences, cannot support a systematic-versus-random placement conclusion. Report this separately from the primary repair-versus-rollback comparison.

## Policy update

Use pinned pretrained causal language models. The default adaptation is LoRA on the query and value projections, with rank eight, scaling sixteen, and zero dropout; the base weights remain fixed. FP32 is the initial numerical setting because the completed midterm runs used it successfully. Training memory and runtime still require measurement.

The implementation uses one fresh on-policy group-relative score-function update per batch. Sampling uses temperature one with no top-p or top-k restriction, so the sampled distribution matches the policy log probabilities used by the objective. The KL coefficient is zero. There is no old-rollout reuse or multi-epoch clipped optimization.

For a group of responses (eight in the larger configuration and four in the CPU benchmark), the advantage is

\[
A_i=(r_i-\bar r)/(s_r+10^{-4}),
\]

where `s_r` is the sample standard deviation. The loss averages sampled-token log probabilities within each response, weights them by detached advantages, and then averages across responses. A constant-reward group contributes zero. If all groups have zero advantages, skip the optimizer and scheduler update while still counting the rollout round. This prevents optimizer momentum from moving the model without a current reward contrast.

This is a deliberately limited group-relative objective, not a full replication of the upstream paper or every GRPO implementation. LoRA, response-length normalization, and the lack of a KL penalty limit the conclusions. Keep them identical across the main branches.

## Branches and budget

Each seed begins with the same clean prefix. Save its pre-fault state, then create the fault-exposed state. Branches share their corresponding prefix rather than independently repeating it.

| Branch | Fault window | After discovery |
| --- | --- | --- |
| Clean | Exact verifier | Continue exact verification |
| Never fixed | Systematic verifier | Keep the systematic verifier |
| Repair and continue | Systematic verifier | Permanently use the exact verifier from the affected state |
| Rollback | Same recorded fault history | Restore the pre-fault training state, then use the exact verifier |
| Random | Within-batch count-matched random false positives | Permanently use the exact verifier |

The primary budget is a fixed number of post-discovery rollout rounds. Use the same prompts-per-round and responses-per-prompt settings. Count rounds even when no optimizer update occurs. Report generated tokens, optimizer updates, generation time, update time, evaluation time, restoration time, and memory separately. Equal rounds are not equal token or wall-clock compute. No equal-compute claim is warranted until a separate measured budget-matching procedure is implemented and run.

Rollback restores model and adapter parameters, optimizer state, scheduler state, random-number state, and the training data cursor. It replays data from the pre-fault position. Its external discovery clock does not move backwards. The clean control is evaluated at the same external round as continuation and rollback. Consequently, this tests the complete restoration policy, including replayed data and optimizer history; it does not isolate parameter restoration alone.

Test uninterrupted and resumed execution under deterministic settings before the research matrix. Record actual checkpoint hashes and parent lineage. Never label a model-only load as full-state rollback.

## Development gates

Before freezing a research run, record a pass or failure for each gate, with the measured values and artifact paths.

1. **Correct scoring and restoration.** Parser boundary tests, reward preservation, finite-loss checks, actual parameter changes on informative batches, and resumed-run agreement pass.
2. **Usable baseline.** The frozen prompt produces reliable format compliance and enough exact success to measure a five-point deficit. The compliance threshold is 95% on development responses, with strict accuracy at least 20% over at least 128 selected-style responses. A low score caused mainly by formatting does not establish weak arithmetic capability.
3. **Fault exposure.** The numerical rule actually awards false positives, including groups with both correct and wrong responses. No exposure means that the intended intervention was not tested. The calibration gate requires at least eight false-positive responses. Also report affected prompt groups and groups containing both correct and falsely rewarded responses. A count concentrated in very few groups limits the intervention; a minimum across-group exposure requirement remains to be fixed before a confirmatory study.
4. **Measurable deficit.** Development runs show a reproducible gap larger than the proposed recovery margin. Distinguish falling accuracy from merely learning less than the clean branch. If there is no deficit, report that finding and do not assign a recovery time.
5. **Feasible budget and precision.** Complete the 50-round benchmark, including policy updates, and estimate the full matrix cost from measured timings. Check that the evaluation set can resolve the intended difference. Do not extrapolate training feasibility from inference time alone.

Choose settings on development evidence and keep all attempted settings in a decision log. A changed fault, parser, or task after looking at confirmatory results starts a new exploratory experiment. It does not silently replace the frozen comparison.

## Outcomes and analysis

Primary results are strict exact-accuracy gaps against the clean branch at matched external rounds, and the continuation-versus-rollback difference after the declared post-discovery budget. Report each seed separately and the across-seed mean and spread. At least two independent training seeds are required; three or more are preferable if the measured budget permits. Two seeds support only limited conclusions about training variation.

The proposed operational recovery rule is accuracy no more than **five percentage points below the paired clean branch for three consecutive scheduled evaluations**. Fix the margin and evaluation interval before confirmatory execution. This is an operational threshold, not proof of statistical equivalence. Report the gaps and their uncertainty alongside any threshold-crossing time. If the interval does not resolve the margin, label the recovery interpretation uncertain. A run not crossing within the budget is right-censored, not evidence of permanent non-recovery. If the first post-repair evaluation already meets the rule, bound the onset by the evaluation schedule rather than assigning an unobserved exact time.

Report strict accuracy, format compliance, numerical last-line accuracy, truncation, accepted-error rate, and the proportion of mixed-reward groups. Current checkpoint evaluation is greedy. Repeated-sampling measures such as observed pass@8 need a separately configured evaluation pass before they can be reported for new checkpoints. Midterm pass@8 remains a historical result under its own decoding settings.

Spread requires a deficit on the untouched-by-reward subtraction task relative to the clean branch. A deficit only on the trained addition task does not establish spread. Claims about previously reliable competence additionally require independently re-evaluated reliable prompts and the paired clean comparison.

Bootstrap whole problems within a seed, pairing the same problems across branches. These intervals describe task-sample uncertainty. They are not a substitute for independent training seeds. Do not count the eight responses to one prompt as eight independent tasks. Keep test labels out of training and model selection. Report all planned endpoints and failed runs; do not select the best checkpoint after inspecting test results.

## Completion conditions

The final research evidence requires completed training trajectories, saved responses and checkpoints, independent rescoring, lineage and hash verification, per-seed comparison tables, and plots generated from those records. Every figure must state the model, task, seeds, budget unit, and uncertainty definition. The archived inference pilot and any integration run stay identifiable as separate evidence.

The next substantial work is the GPU benchmark and gated multi-seed matrix. Extending to every freely accessible model would not replace that core comparison. A second model family is useful after it passes the same gates. The eventual result may be a persistent deficit, quick recovery, no measurable damage, or a comparison unresolved by the available budget. The project cannot guarantee which outcome will occur.

Related studies and current novelty limits are recorded in [RELATED_WORK.md](RELATED_WORK.md).
