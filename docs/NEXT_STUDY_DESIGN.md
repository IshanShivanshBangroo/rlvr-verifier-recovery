# Stronger verifier-error study

## Status and question

This document separates completed development evidence from the experiments that remain to be run. It was written after the first small training study and the fresh 64-question calibration, before the larger training qualification. It is a development protocol, not a claim of external preregistration.

The research question is whether a systematic numerical verifier error causes a measurable loss of previously demonstrated competence, whether that loss appears on an adjacent task, and whether correcting the verifier is sufficient to recover compared with restoring the complete pre-fault training state. A working repository alone does not answer that question. The contribution must be an empirical result with a clear scope, controls, uncertainty, and reproducible evidence. Neither a positive result nor publication or a particular grade is guaranteed.

The earlier two-seed run established that the training, checkpoint, and audit pipeline executes. It did not establish capability regression: the systematically faulty branches were not worse than their clean controls at discovery. It also had only 32 held-out questions per task, no independent competence screening, eight false rewards per seed, and random placement was forced in 23 of 24 random-condition batches. Those results remain part of the record.

## Completed fresh calibration

The artifact directory is `results/qualification/qwen05b_fresh_64x8_cap32`. Its raw responses, immutable model revision, task records, source snapshot, hashes, and independent scoring audit are retained. The calibration used Qwen2.5-0.5B-Instruct, the existing few-shot prompt, 64 new addition questions, eight sampled responses per question, and a 32-token cap. The sampling distribution was temperature 1, top-p 1, and top-k 0.

| Quantity | Observed value |
|---|---:|
| Strictly correct responses | 425 / 512 |
| Responses satisfying the answer format | 488 / 512 (95.31%) |
| Truncated responses | 1 / 512 |
| Eligible wrong responses | 63 |
| Wrong responses accepted by the systematic verifier | 28 |
| Distinct questions with a false reward | 9 |
| Questions containing both a correct response and a false reward | 9 |

The existing 95% format-compliance development threshold was met; the prompt was therefore retained. This sample proportion does not establish that population compliance exceeds 95%. A question-level bootstrap with 10,000 resamples and seed 721039 gives a 95% percentile interval of approximately 93.55% to 97.07%, keeping each question's eight responses together.

For each fixed consecutive batch, let `E` be the number of eligible wrong responses and `K` the number accepted by the systematic verifier. A count-matched random control has a genuine placement choice exactly when `0 < K < E`. If `K=0` or `K=E`, changing the random seed cannot create a different assignment.

| Questions per training batch | Batches with a placement choice | Sampled random assignments differing from systematic |
|---|---:|---:|
| 2 | 3 / 32 | 2 / 32 |
| 4 | 4 / 16 | 2 / 16 |
| 8 | 5 / 8 | 5 / 8 |

Eight questions per batch is selected using these development results. All five batches with false rewards had a placement choice; the other three had no false rewards. This is an explicit change from the earlier small run. It expands the pool of eligible errors without changing the fault rule or inventing model responses. Eight calibration batches are still a small sample; the actual training study must verify that the random control stays informative. Questions are kept in their frozen order, rather than assembled into batches after inspecting their errors.

## Stage 1: training qualification

The next run uses two independent training seeds and separate data from both prior experiments and the fresh calibration. The proposed split seed is `571031`, with training seeds `173` and `271`. The full candidate split has 1,184 unique operand pairs and has been checked against the 384 pairs used in the preceding experiments and calibration; no overlap was found. The final run manifest must bind the exact split and source hashes.

| Setting | Qualification value |
|---|---|
| Model | Qwen/Qwen2.5-0.5B-Instruct |
| Revision | `7ae557604adf67be50417f59c2c2f167def9a775` |
| Trainable parameters | LoRA rank 8 on q_proj and v_proj |
| Learning rate | 0.0001 |
| Clean prefix | 5 rollout rounds |
| Fault window | 30 rollout rounds |
| Recovery window | 0 rounds |
| Listed branches | `clean`, `continue`, `random` |
| Questions per round | 8 |
| Responses per question | 8 |
| Sampling and evaluation token cap | 32 |
| Training questions | 512 |
| Separate development questions | 32 |
| Independent screening questions | 128 |
| Screening rule | At least 7 strict passes in 8 sampled responses |
| Held-out addition questions | 256 |
| Held-out subtraction questions | 256 |
| Evaluation interval | 30 rounds, with required phase-boundary evaluations |
| Resume interval | 5 rounds |

The `continue` entry is required even with zero recovery rounds: the present runner executes the shared systematic-fault trajectory only when `continue` or `never_fixed` is listed. A configuration containing only `clean` and `random` would omit the actual systematic training condition. With zero recovery rounds, `continue` records the discovery state but does not perform repair training.

This qualification executes 95 training rounds per seed: five shared clean rounds, 30 shared systematic rounds, 30 clean-control rounds, and 30 random-control rounds. At 64 responses per round, that is 6,080 training responses per seed and 12,160 across both seeds. Screening adds 1,024 sampled responses per seed. Evaluation uses new greedy generations on the frozen held-out questions and the independently selected reliable cohort.

The greedy evaluation batch size is an engineering parameter. A completed benchmark on 32 development questions found identical generated texts and finish states at batch sizes 4, 8, and 16, with 31 correct answers at each size. Measured time was 0.633, 0.528, and 0.511 seconds per response, respectively, and peak memory was approximately 3.15 GiB. Select evaluation batch size 16 and freeze it before qualification. This small check does not prove invariance on every future question. Training generation remains memory-bounded and retains every response. The benchmark records are in `results/qualification/qwen05b_greedy_batch_benchmark`.

### Qualification decisions

These rules are declared before the larger training run. They are practical eligibility checks, not statistical guarantees:

1. **Actual fault exposure:** in each seed, require at least 16 false rewards across at least eight distinct training questions, at least eight question-groups containing both correct and falsely rewarded responses, and actual optimizer updates during the faulty phase. Also report the total number of eligible errors, their relative numerical errors, and concentration by question. The thresholds prevent calling a nearly unexposed run a recovery study.
2. **Informative random condition:** in each seed, require a placement choice in at least eight of the 30 random-condition rounds, and actual random assignments different from their same-output systematic counterfactual in at least five rounds. Report every round, including zero-error and forced-placement rounds. If these conditions fail, the random comparison is weak even when its code is correct.
3. **Target deficit:** the clean branch must exceed the systematic branch by more than five percentage points in strict accuracy at discovery in both seeds. The numerical-correctness difference must also be positive and the absolute format-compliance difference must be at most five points. This preserves the existing executable research gate. Report paired confidence intervals and discordant-question counts; crossing an eligibility threshold is not itself proof of a population effect.
4. **Regression versus slower learning:** compare the faulty branch with its own pre-fault evaluation as well. A clean-versus-faulty gap alone can reflect slower improvement. Call it capability regression only when the faulty branch loses independently measured competence relative to pre-fault performance, with numerical correctness supporting that interpretation. Otherwise use the narrower description, learning suppression.
5. **Reliable cohort:** report its size, each screening count, fresh baseline accuracy, pre-fault accuracy, and all later scores. The 7-of-8 selection criterion is a noisy screen, not proof that the true success probability exceeds a particular threshold. The primary endpoint remains the full held-out set. If fewer than 40 questions qualify, treat reliable-cohort results as descriptive; do not lower the selection threshold after seeing outcomes.

A failed qualification remains a completed result. Do not extend the fault window repeatedly until a desired deficit appears, alter the 10% fault rule to improve significance, discard an inconvenient seed, or reuse the qualification test set as the final test set. A substantive change creates a new named development attempt and must retain the failed one. If the deficit is absent, report the estimated effect and its uncertainty under this exposure and budget; recovery has not been demonstrated because there is no established loss to recover from.

## Stage 2: conditional confirmatory recovery study

Only after the qualification results justify a recovery experiment should `scripts/prepare_research.py` prepare a new frozen study. Use fresh training and evaluation data, three new training seeds, and unchanged model, prompt, sampler, fault rule, optimizer settings, batch composition, and token cap. The preparation step must exclude every operand pair used in development and bind the scientific source hashes. Finish any scientific code changes before qualification; otherwise rerun the relevant qualification under the final implementation.

The five conditions are:

| Condition | Before discovery | After discovery |
|---|---|---|
| Clean | Exact verifier throughout | Continue with exact verifier |
| Never fixed | Systematic faulty verifier | Keep the faulty verifier |
| Correct verifier | Shared systematic trajectory | Correct the verifier and retain the learned training state |
| Full-state rollback | Shared systematic trajectory for the observed failure | Restore pre-fault model, optimizer, scheduler, RNG, and data cursor; then use the exact verifier |
| Random control | Count-matched random false rewards on its own rollouts | Use the exact verifier |

Use five clean-prefix rounds, 30 fault rounds, and 30 post-discovery rounds, with evaluations every ten post-discovery rounds. All five strategies receive the same number of post-discovery rollout rounds. Full-state rollback replays the earlier data/RNG trajectory by design. Its comparison measures the complete rollback strategy; it does not isolate the causal effect of resetting optimizer state or model weights separately.

The full run executes 245 training rounds per seed. At eight questions and eight responses per round, this is 15,680 training responses per seed and 47,040 across three seeds, plus screening and evaluation. This larger cost is why qualification comes first.

### Precision and endpoints

The primary endpoint is the paired difference in held-out addition accuracy between correcting the verifier and full-state rollback after 30 post-discovery rounds. Report both strategies' gaps from the clean condition and the never-fixed comparison as supporting results. Subtraction is the prespecified adjacent-task outcome. These are two arithmetic task families, not evidence across general language-model capabilities.

Choose the final number of held-out questions using only qualification outcomes, before generating or evaluating the new test set. Start with 256 questions per task and increase to 512, 1,024, or 2,048 when necessary. For planning, let `d_upper` be an upper uncertainty bound on the paired discordance fraction from the qualification comparisons. A conservative approximate requirement for a five-percentage-point half-width is `n >= 1.96^2 * d_upper / 0.05^2`; round up to the next listed sample size. This is a planning approximation, not a guarantee of final confidence-interval width. If the available free compute cannot support the chosen size, report the actual precision limit instead of claiming a decisive result.

Use paired resampling of question IDs within each seed, retaining all checkpoint outcomes together for a sampled question. For checkpoint sampling metrics, retain all eight responses together. Report exact paired discordance counts and the exact McNemar test alongside intervals for binary endpoints. Treat secondary comparisons as exploratory unless a multiplicity adjustment was specified before the run. Three training seeds are three independent training replicates; thousands of generated responses must not be treated as thousands of independent model runs. Show every seed and the descriptive across-seed mean. If an interval is calculated for the mean conditional on these three trained seeds, resample common question IDs jointly across seeds and label that conditioning explicitly. Any population claim about training randomness remains limited by the number of seeds.

The reliable cohort is selected with independent sampled responses before training and evaluated with fresh generations. Its initial screening results must never be reused as its measured baseline. Report uncertainty and the number selected; do not remove questions later because the faulty branch answers them poorly.

An operational recovery event may be defined in advance as a gap of no more than five percentage points from the clean control at three consecutive scheduled checkpoints. Report whether uncertainty also supports that margin. Otherwise label the result unresolved. A recovery time beyond the observation window is right-censored, not zero or a failed numeric value. Absence of a significant difference does not establish equivalence.

The current training runner evaluates one greedy response per held-out question. It therefore reports greedy strict accuracy, not observed pass@8. If an additional sampled endpoint is added, predeclare its questions and sampling seeds, generate eight genuinely new responses per question, and report its extra cost. Do not relabel training-group or screening statistics as held-out pass@8.

## What the random control can establish

Within each random-control batch, the false-positive count is matched to the number that the systematic verifier would accept on those same saved responses. Correct rewards are preserved. This is an exact same-output scoring comparison.

Once training policies diverge, the systematic and random branches generate different answers. Their cumulative false-positive counts are therefore not guaranteed to match. The dynamic experiment compares two on-policy reward rules; it is not a pure intervention on placement with an identical corruption count across entire trajectories. Report both trajectories' actual counts and eligible-error denominators at every checkpoint. A claim that placement alone explains a dynamic difference needs an additional same-rollout update experiment or a separately specified matched-exposure design. It must not be inferred merely from the name “count-matched random control.”

The saved-output analysis can still show exactly where false rewards move across groups, how many mixed groups become all-positive, and how normalized advantages change. Uniform rewards erase the group-relative training signal by construction; the new empirical question is how often this happens under the actual model and whether it predicts subsequent competence loss. Do not present that algebraic fact as a new general theorem.

## Compute and cost accounting

The earlier run required about 1,700.6 seconds for 1,568 training responses and 1,793.5 seconds for 2,944 greedy evaluation responses on this CPU. Those observed rates imply approximately 3.7 hours of training alone for the 12,160-response qualification and 14.2 hours of training alone for the 47,040-response confirmatory study. Screening, evaluation, checkpointing, the longer token cap, and changed batching add cost. These are planning extrapolations; replace them with measured throughput from the new run before promising a completion time.

Keep the study on existing free compute. A hosted inference endpoint cannot substitute for access to policy weights and optimizer state in this experiment. More hosted models alone would not fix low exposure, a forced random control, selected-set bias, or uncertain estimates.

Equal rollout rounds are the primary budget comparison. Also report generated tokens, retained update tokens, actual optimizer steps, generation time, update time, evaluation time, checkpoint and restore time, peak memory, and hardware. In the current runner `restore_seconds` is recorded separately; branch elapsed time does not include the initial restore and branch-start evaluation. Include those costs explicitly in an end-to-end cost table.

Plot performance against both rollout rounds and measured cumulative tokens/time. Compare only observed checkpoints within common cost ranges. Do not call the experiment compute-matched just because rollout counts agree, and do not treat interpolation between checkpoints as an actual evaluated model state. A claim of better performance under an exact token or wall-time budget requires a separately frozen budget experiment.

## Evidence required before a research claim

Retain every calibration attempt, split, configuration, sampled response, reward assignment, checkpoint lineage, per-round exposure record, screening decision, run manifest, and audit result. Recompute reported tables and figures from saved responses. Verify parser and exact arithmetic cases independently; verify that no truncated or malformed response receives a false reward; verify group assignments, false-positive counts, data disjointness, checkpoint restoration, actual optimizer updates, and all completed-seed counts.

The useful possible outcome is a bounded finding about when verifier correction and complete rollback differ after a documented failure. A well-measured null result is also informative within its stated model, tasks, fault, and compute budget. General novelty requires a current primary-source literature comparison of systematic verifier errors and recovery methods. This protocol does not assert that repair versus rollback is already a novel research contribution. The final report should distinguish completed evidence, unsuccessful attempts, planned extensions, and remaining limits without presenting any planned number as an observed result.
