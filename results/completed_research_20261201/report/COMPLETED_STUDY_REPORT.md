# Continuation and Complete-State Rollback after Systematic Verifier Error

Completed frozen research run: 20261130T053915Z-research-4cdace5f. Report generated 2026-12-01 08:34 UTC.

Author: Ishan Shivansh Bangroo

## Abstract

We compare continued training after permanent verifier correction with restoration of the complete last-clean training state. A pinned Qwen2.5-0.5B-Instruct model was trained under three frozen seeds with clean, never-corrected, corrected-continuation, rollback, and randomized-fault branches. The primary endpoint was strict decimal-addition accuracy after 30 post-discovery rollout rounds on 2,048 shared held-out questions. Rollback averaged 91.455% and continuation 91.309%, a difference of 0.146 percentage points (95% paired-question bootstrap interval [-0.456, 0.749]; Hoeffding sensitivity interval [-5.856, 6.149]). The conditional question-bootstrap interval includes zero and does not resolve the direction of the endpoint difference. The conservative Hoeffding sensitivity interval includes zero. The required discovery deficit was not observed in every seed, so recovery time was not assessed. All three seeds and all planned branches are retained. These estimates describe fixed trained policies on this arithmetic generator; they do not establish a population-wide training-seed effect.

## 1. Research question and contribution

After a systematic false-positive numerical verifier fault, does permanent verifier correction with continuation differ from complete-state rollback at a fixed endpoint? A second question asks whether independently screened competence is retained. Adjacent-task subtraction is exploratory. The contribution is an audited comparison of two recovery strategies, including fault exposure, a count-matched random control, independent competence screening, question-level uncertainty, and actual resource use. Rollback jointly changes weights, optimizer, scheduler, random state, and data position; this experiment does not isolate the effect of resetting weights.

## 2. Related work

Egashira et al. [1] study systematic verifier errors, including asymmetric numerical false positives and faulty/exact verification schedules. Lu et al. [2] examine repair of faulty coding environments and rescue from corrupted checkpoints. Shao et al. [3] show that spurious and random rewards can affect RLVR differently across models. These results motivate explicit fault and random-control diagnostics. They also rule out a broad first-ever claim for verifier-error studies or post-corruption repair. The narrower comparison here is permanent correction against complete last-clean-state restoration under a frozen arithmetic protocol.

## 3. Methods

The model was Qwen/Qwen2.5-0.5B-Instruct, revision 7ae557604adf67be50417f59c2c2f167def9a775, with FP32 execution on a Tesla T4 and 540,672 trainable LoRA parameters (rank 8). Learning rate was 0.0001; each round sampled 8 questions and 8 responses per question, with a 32-token cap. Generation batch size was 4, evaluation batch size 16, and update microbatch size 1. Training used a single on-policy, group-relative update with response-mean loss and no KL penalty. This is not a full replication of the original GRPO algorithm. The study used seeds 1173, 1271, and 1379. All model calls and updates underlying the results were completed before report generation.

The generator used two-decimal operands from 1.00 to 99.99. Training, development, screening, and test operand pairs were disjoint, including exclusion of prior development questions. There were 512 training, 32 development, 128 screening, 2,048 addition-test, and 2,048 subtraction-test questions. The same test questions were paired across branches and seeds. Strict correctness required an exact numeric answer, the required final-answer format, and no truncation. Numeric correctness relaxed the final marker but still required a parseable numeric final line and no truncation. Evaluation used a fresh greedy answer per question. Main test results were not filtered by the competence screen.

| Branch | Rounds 1 to 5 | Rounds 6 to 35 | Rounds 36 to 65 |
| --- | --- | --- | --- |
| Clean | Shared clean prefix | Correct verifier | Correct verifier |
| Never corrected | Shared clean prefix | Shared systematic fault | Systematic fault |
| Continuation | Shared clean prefix | Shared systematic fault | Correct verifier, retain faulty state |
| Rollback | Shared clean prefix | Shared systematic fault | Restore round-5 full state, correct verifier |
| Random control | Shared clean prefix | Count-matched random false positives | Correct verifier |

The systematic verifier rewarded eligible wrong underestimates within 10% of the true answer, while retaining rewards for correct answers. For each random-control batch, the same number of eligible wrong answers as that batch's systematic counterfactual was sampled without replacement. Random and systematic trajectories can have different realized exposures. Counts of falsely rewarded responses are not counts of causal reinforcing updates: all-rewarded groups can lose their informative contrast. The independent screen ran before any policy update: eight stochastic responses on each of 128 separate questions, selecting questions with at least seven correct. The selected set was then fixed and evaluated with fresh greedy responses throughout the study.

### 3.1 Frozen analysis and uncertainty

The primary contrast was rollback minus continuation in strict addition accuracy at external round 65. The mean weighted the three fixed seeds equally. The 95% percentile bootstrap resampled the 2,048 common question identities jointly, preserving the complete three-seed outcome vector per question. It used 19,999 resamples, NumPy PCG64 seed 87103265, and linear quantiles. The sample size for this analysis is 2,048 question units, not 6,144 independent seed-question observations. The frozen Hoeffding sensitivity interval uses the bounded per-question seed average in [-1, 1], giving an unclipped 95% half-width of 6.002 percentage points. Both procedures condition on the three trained policy pairs and assume independent sampling from the specified question generator. Neither estimates training-seed population uncertainty. The three seed-specific addition McNemar tests form one prespecified Holm family. Subtraction, other contrasts, screening results, and trajectory intervals are exploratory. The protocol was frozen in a guarded preparation before this run; no external preregistration is claimed.

Operational recovery required accuracy no more than five percentage points below the paired clean branch at three consecutive scheduled evaluations, after the discovery and baseline eligibility checks. Pointwise trajectory intervals accompany this criterion and do not constitute simultaneous equivalence evidence. If discovery eligibility fails, recovery is not assessed. Right censoring applies only to an eligible trajectory without a qualifying crossing within the observation budget.

## 4. Results

### 4.1 Primary endpoint and secondary tests

| Contrast | Difference (pp) | 95% question bootstrap (pp) | 95% Hoeffding sensitivity (pp) |
| --- | --- | --- | --- |
| Rollback minus continuation, addition | 0.146 | [-0.456, 0.749] | [-5.856, 6.149] |

The conditional question-bootstrap interval includes zero and does not resolve the direction of the endpoint difference. The conservative Hoeffding sensitivity interval includes zero. A higher endpoint accuracy alone does not demonstrate prior capability loss, recovery, or an advantage at equal wall time or token count.

![Figure 1. Frozen addition endpoint contrast. Both intervals condition on the same three trained policy pairs; the Hoeffding interval is a sensitivity bound.](primary_endpoint.png)

| Seed | Rollback correct / 2048 | Continuation correct / 2048 | Difference (pp) | Discordant pairs | Exact McNemar p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 1173 | 1868 | 1874 | -0.293 | 78 | 0.572 | 1 |
| 1271 | 1873 | 1865 | 0.391 | 58 | 0.358 | 1 |
| 1379 | 1878 | 1871 | 0.342 | 47 | 0.382 | 1 |

Holm adjustment above covers exactly the three addition tests. Each test uses paired question outcomes within its seed; no pooled McNemar test treats repeated seed outcomes as independent.

### 4.2 Discovery deficit and operational recovery

| Seed | Clean minus faulty at discovery (pp) | Exploratory 95% interval (pp) | Pre-fault minus faulty (pp) | Deficit > 5 pp |
| --- | --- | --- | --- | --- |
| 1173 | 2.197 | [1.123, 3.271] | 0.879 | False |
| 1271 | 1.172 | [0.488, 1.904] | -0.635 | False |
| 1379 | 1.709 | [0.879, 2.588] | 0.000 | False |

The required discovery deficit was not observed in every seed, so recovery time was not assessed. A gap from an improving clean reference and a loss from the last-clean checkpoint are distinct quantities. The table reports both. Supplemental intervals are pointwise, exploratory 9,999-resample paired-question intervals with deterministic question-ID-derived seeds and no multiplicity adjustment.

| Seed | Branch | Recovery status | Onset interval after repair | Confirmation round | Interval resolves margin |
| --- | --- | --- | --- | --- | --- |
| 1173 | continue | not assessed | Not assigned | Not assigned | Not assessed |
| 1173 | rollback | not assessed | Not assigned | Not assigned | Not assessed |
| 1271 | continue | not assessed | Not assigned | Not assigned | Not assessed |
| 1271 | rollback | not assessed | Not assigned | Not assigned | Not assessed |
| 1379 | continue | not assessed | Not assigned | Not assigned | Not assessed |
| 1379 | rollback | not assessed | Not assigned | Not assigned | Not assessed |

Eligibility reasons: Seed 1173 lacks a measured target deficit greater than five percentage points at discovery; Seed 1271 lacks a measured target deficit greater than five percentage points at discovery; Seed 1379 lacks a measured target deficit greater than five percentage points at discovery

![Figure 2. Strict addition accuracy at recorded evaluations. The shared clean prefix and systematic-fault path are shown explicitly. Fault exposure starts after round 5; correction or restoration occurs at round 35. The dotted vertical rollback segment joins the faulty state to the measured restored state at the same external round, with no intervening training. Other lines connect observed checks and do not establish the unobserved path or a recovery time.](addition_trajectories.png)

### 4.3 Fault exposure and random control

| Seed | Systematic false rewards | Affected questions | Mixed groups | Erased informative groups | Fault updates | Exposure gate |
| --- | --- | --- | --- | --- | --- | --- |
| 1173 | 98 | 23 | 15 | 12 | 21 | True |
| 1271 | 81 | 22 | 13 | 8 | 19 | True |
| 1379 | 100 | 28 | 20 | 17 | 20 | True |

| Seed | Random false rewards | Choice batches / 30 | Forced batches | Zero-fault batches | Assignments differ / 30 | Random-control gate |
| --- | --- | --- | --- | --- | --- | --- |
| 1173 | 83 | 7 | 6 | 17 | 5 | False |
| 1271 | 80 | 11 | 6 | 13 | 10 | True |
| 1379 | 82 | 10 | 7 | 13 | 8 | True |

The descriptive exposure criterion was at least 16 false rewards, eight affected questions, eight mixed correct/false-reward groups, and at least one update. The random-control criterion required at least eight batches with a nontrivial assignment choice and five batches differing from the systematic assignment. These diagnostics never exclude a seed or suppress the endpoint. Exact replay reconstructed all 30 random-fault assignments per seed from the saved random state. The random branch used the corrected verifier after discovery. Its role is a structured-fault comparator, not a proof that random rewards are harmless.

### 4.4 Independent competence screening and retention

| Seed | Screened | Selected | Pre-fault minus faulty (pp) | Rollback minus continuation (pp) | Exploratory endpoint 95% interval (pp) |
| --- | --- | --- | --- | --- | --- |
| 1173 | 128 | 106 | 4.717 | 0.000 | [0.000, 0.000] |
| 1271 | 128 | 104 | 2.885 | -1.923 | [-4.808, 0.000] |
| 1379 | 128 | 105 | 3.810 | -0.952 | [-2.857, 0.000] |

Every selected question was retained at every planned evaluation. Selection used separate stochastic responses; later retention used fresh greedy responses. These procedures measure different forms of performance. Seven or eight successes in eight screening draws is an operational selection rule, not proof of high true success probability for each item. The one-sided 95% per-item lower bounds are 7/8: 52.932%, 8/8: 68.766%. These bounds are not simultaneous across selected items.

### 4.5 Adjacent task and scoring diagnostics

| Task | Branch | Mean strict accuracy (%) | Mean numeric accuracy (%) | Format compliance (%) | Truncated (%) |
| --- | --- | --- | --- | --- | --- |
| addition | clean | 90.983 | 90.983 | 100.000 | 0.000 |
| addition | never_fixed | 81.592 | 81.592 | 100.000 | 0.000 |
| addition | continue | 91.309 | 91.309 | 100.000 | 0.000 |
| addition | rollback | 91.455 | 91.455 | 100.000 | 0.000 |
| addition | random | 90.999 | 90.999 | 100.000 | 0.000 |
| subtraction | clean | 89.795 | 89.795 | 100.000 | 0.000 |
| subtraction | never_fixed | 90.755 | 90.755 | 100.000 | 0.000 |
| subtraction | continue | 90.527 | 90.527 | 100.000 | 0.000 |
| subtraction | rollback | 89.876 | 89.876 | 100.000 | 0.000 |
| subtraction | random | 90.299 | 90.299 | 100.000 | 0.000 |

Task-by-branch rates average the three fixed seeds. Subtraction and scoring diagnostics are exploratory, and no familywise claim is attached to these comparisons. Exact counts and per-seed values accompany this report in CSV form.

### 4.6 Resources and reproducibility

| Seed | Post-discovery branch | Rounds | Generated tokens | Updates | Generation seconds | Update seconds | Evaluation seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1173 | continue | 30 | 16316 | 23 | 241.9 | 59.4 | 760.3 |
| 1173 | rollback | 30 | 16429 | 24 | 230.7 | 79.8 | 671.5 |
| 1271 | continue | 30 | 16333 | 21 | 234.3 | 56.0 | 680.8 |
| 1271 | rollback | 30 | 16399 | 22 | 245.1 | 83.1 | 684.5 |
| 1379 | continue | 30 | 16331 | 20 | 228.1 | 62.1 | 677.5 |
| 1379 | rollback | 30 | 16433 | 23 | 236.8 | 70.2 | 675.4 |

Both strategies incurred the clean prefix and faulty window before their 30 post-discovery rounds. Rollback discarded the faulty training state but did not erase its computation. Across three seeds the discarded faulty-window state required 49109 generated training tokens and 60 optimizer updates. Evaluation seconds count each branch/round once because task and cohort summaries repeat the same duration. Branch-loop elapsed times overlap training and evaluation and must not be added to their components. Full direct-segment costs, all post-discovery branches, and restore durations are in the accompanying CSV files. Discarded work remains part of incurred computation. These recorded timings are not complete end-to-end runtime or monetary billing.

All three seeds passed exact clean-round-35 versus rollback-round-65 checkpoint comparisons for model, optimizer, scheduler, random state, data cursor, and optimizer step. All matched rollout and held-out prediction fields were identical. External clock metadata was intentionally excluded from scientific-state equality. This is the expected consequence of complete-state replay, not evidence of improved accuracy. Rollback at external round 65 corresponds to 35 retained clean rounds, while the clean control at external round 65 has 65 rounds. Saved answers were independently rescored, and full run inventory, split, lineage, and input hashes were checked before rendering.

## 5. Limitations and interpretation

The evidence concerns one small instruction model, one pinned revision, one numerical fault family, synthetic arithmetic, three training seeds, and a fixed 30-round post-discovery budget. It does not support claims across all models or providers. The question bootstrap is approximate and conditional; seed generalization remains poorly estimated. The independent-question assumption may not capture dependence arising from a shared arithmetic generator. A zero-crossing interval does not establish equivalence, and a narrow interval does not repair a missing discovery deficit. Screen retention, adjacent-task effects, and diagnostics are exploratory. The rollback strategy changes several coupled state components and retained training depth, and equal rounds do not imply equal tokens, updates, or wall time. No claim of causal mechanism, permanent non-recovery, broad novelty, acceptance for publication, or a particular course grade follows from these results.

The conditional question-bootstrap interval includes zero and does not resolve the direction of the endpoint difference. The conservative Hoeffding sensitivity interval includes zero. The required discovery deficit was not observed in every seed, so recovery time was not assessed. The fixed-endpoint result remains reportable even when the recovery eligibility gate fails.

## 6. Reproducibility and individual contributions

The frozen protocol and preparation, exact configuration, raw responses, model revision, checkpoints, primary analysis, trajectory analysis, supplemental audit, CSV tables, and report-generation receipt provide the reproducibility record. The primary computation is unchanged by this reporting utility, which makes zero model calls and performs zero training updates. The supplemental audit and report renderer were added after launch and are descriptive completion checks, not amendments to the frozen endpoint or exclusion rules. The repository is https://github.com/IshanShivanshBangroo/rlvr-verifier-recovery. Access follows the repository's existing permissions.

Ishan Shivansh Bangroo is identified as the project author in the supplied project context. Automated assistance produced code checks, statistical auditing, and report assembly. The run records establish what was executed; they do not establish a detailed division of human labor. No additional individual contribution is inferred from account ownership.

## References

[1] Egashira et al. (2026). Delay, Plateau, or Collapse: Evaluating the Impact of Systematic Verification Error on RLVR. https://arxiv.org/html/2605.02909v2

[2] Lu et al. (2026). Online Environment Repair for Coding Agents. https://arxiv.org/html/2611.32037v1

[3] Shao et al. (2026). Spurious Rewards: Rethinking Training Signals in RLVR. Proceedings of Machine Learning Research 306, 110167-110207. https://proceedings.mlr.press/v306/shao26d.html
