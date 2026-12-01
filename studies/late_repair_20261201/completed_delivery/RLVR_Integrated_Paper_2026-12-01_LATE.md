# Verifier correction and training-state restoration
Ishan Shivansh Bangroo  
The Pennsylvania State University  
IST 597-002, Advances in Generative AI and Applications  
Integrated late-study revision, 1 December 2026

## Abstract

Correcting an erroneous reward verifier leaves a choice about the training state to retain. We compare permanent correction with continued training against restoring the complete last-clean state in a pinned small-model arithmetic setting. The original three-seed study intervened at round 35. Its discovery deficits failed the prespecified gate, and its fixed rollback-minus-continuation endpoint was +0.146 percentage points, with conditional 95% interval [-0.456, +0.749]. Continued faulty training subsequently produced an exploratory 9.391-point deficit below clean. This motivated a separately frozen follow-up at round 65 using the same three histories and fresh held-out questions. All twelve late trajectories completed and passed independent scoring. Every fresh discovery gap exceeded five points. After thirty new rounds, rollback minus continuation was -1.628 points, with conditional question-bootstrap interval [-2.246, -1.025]. Rollback nevertheless had a smaller time-averaged deficit below clean and met the operational recovery criterion earlier. These findings distinguish the path of repair from final accuracy. They support no universal rollback recommendation, no equivalence claim, and no inference over a population of new training seeds.

## 1 Research question and prior work

When a numerical verifier rewards structured errors, replacing it with an exact checker changes future rewards but does not specify which training history should be retained. The question here is whether continuing the affected state and restoring the complete last-clean state differ at a fixed additional round budget. Independent task accuracy, changes from prior competence, the deficit below clean training and the duration of that deficit are separate outcomes.

Systematic false-positive verifier errors and their harmful training effects are established in Egashira et al. [1]. Online environment repair for coding agents is studied by Lu et al. [2]. Thus neither harmful verifier errors nor post-corruption repair is a first contribution here. The narrower contribution is an audited comparison of complete strategies, with two distinct intervention studies and explicit limits on recovery interpretation. Qin et al. study temporal self-distillation and adaptive rollback with guidance from a later checkpoint [3]. Their objective differs from our fixed comparison after correcting a faulty verifier. We make no first-RLVR-rollback claim.

## 2 Shared experimental methods

The training model is Qwen2.5-0.5B-Instruct at revision 7ae557604adf67be50417f59c2c2f167def9a775. It uses FP32 and rank-eight LoRA on a Tesla T4, with learning rate 0.0001. Each rollout round samples eight training questions and eight responses per question, with a 32-token cap, temperature one and no top-p or top-k restriction. Evaluation uses fresh greedy responses. Subtraction is an adjacent evaluation task; it appears in the fixed demonstration prompt but receives no training reward.

Strict correctness requires a complete response, a valid final line beginning with ####, and exact equality to the integer-cent reference. Correct rewards are preserved. For eligible wrong numerical answers, the faulty rule also awards credit when -0.10 <= (prediction - reference) / abs(reference) < 0. Zero references retain exact checking. Invalid formatting and budget-truncated outputs receive no false reward.

Training uses standardized within-question advantages, sample standard deviation and a 0.0001 stabilizer. It is a single-update, fresh on-policy, zero-KL group-relative procedure, not a complete multi-epoch GRPO implementation. Constant-reward groups have zero advantage. If every group has zero advantage, the optimizer and scheduler do not step. Rollout rounds therefore differ from optimizer-update counts.

Full-state restoration includes weights, optimizer, scheduler, random state, training-data position and optimizer count. It evaluates the complete strategy and cannot identify which restored component accounts for an outcome. Evaluation preserves training random state. Exact source and preparation hashes bind the follow-up to the original audited update and scoring implementation.

## 3 Original experiment and follow-up rationale

The original study contains three research seeds, 1173, 1271 and 1379, with five branches each. Five clean rounds precede thirty rounds of fault exposure. At external round 35, continuation corrects the verifier while retaining the affected state; rollback restores the complete round-five state before corrected training. Clean, never-corrected and count-matched random-error controls remain part of the original design. All fifteen branches complete through external round 65.

The original primary rollback-minus-continuation estimate is +0.146484375 points, with conditional 95% paired-question interval [-0.455729167, +0.748697917]. Mean strict addition accuracy is 91.455% for rollback and 91.309% for continuation. The interval resolves neither direction nor equivalence. Discovery gaps of 2.197, 1.172 and 1.709 points fail the required deficit above five points in every seed, so original recovery time remains not assessed. No later observation changes that gate.

At original round 65, never-corrected accuracy was exploratorily 9.391276 points below clean, with conditional interval [-11.003, -7.780]. This later deterioration motivated the separate follow-up. One original seed failed a random-control diagnostic; all original seeds remained included. The original 27-page report and its raw records are preserved as a separate version.

### 3.1 Frozen late-correction design

The late intervention time and source histories were selected after observing the original results. The new protocol and executable source were committed before new holdout responses as 140fe209a2fe4c01e720cf929d9f1719bc8dbd39. This is prospective freezing of the follow-up, not an external preregistration or independent training-seed replication.

For each history, clean starts from original clean round 65; continuation and never-corrected start from the same faulty round-65 checkpoint; rollback restores the full pre-fault round-five state. Every branch receives thirty additional rounds. Clean and repaired branches receive exact rewards; never-corrected retains the original fault. At the endpoint, rollback retains thirty-five training rounds, while continuation has advanced to ninety-five. The discarded faulty work was already incurred.

Preparation fixed 2,048 new addition and 2,048 new subtraction questions, excluding 6,703 known operand pairs. Questions are shared across histories and branches. Addition is evaluated at rounds 0, 10, 20 and 30; subtraction at 0 and 30. The scheduled totals are 360 branch-round records, 23,040 training responses and 147,456 evaluation responses. All were retained.

### 3.2 Inference and eligibility

The primary endpoint is mean rollback-minus-continuation strict addition accuracy at round 30, giving equal weight to the three fixed histories. The 19,999-draw bootstrap resamples 2,048 question identities while preserving each full three-seed vector. PCG64 seed 2026120101 and linear 2.5% and 97.5% quantiles are fixed. The question interval does not quantify variability across future training seeds. A conservative Hoeffding interval is reported separately. Three seed-specific exact McNemar tests form the secondary Holm family.

The fresh recovery gate requires clean0-minus-continuation0 to exceed five points in every history. Operational recovery requires a deficit no greater than five points at three consecutive scheduled checks. First qualification and confirmation are distinct. First qualification at ten bounds onset to (0, 10]; failure to obtain three checks is right censoring within the fixed budget.

The time-averaged clean deficit uses normalized trapezoid weights 1/6, 1/3, 1/3 and 1/6. It includes the immediate restored state at round zero. Secondary question intervals are pointwise. Subtraction uses separate identities and bootstrap seed 2026120102. Neither pooled inference across the old and new question sets nor a choice of favorable histories is permitted.

## 4 Late-study results

After 30 additional rollout rounds, strict addition accuracy averaged 90.902% for rollback and 92.529% for corrected continuation. The paired difference was **-1.628 percentage points**, with a 95% conditional question-bootstrap interval of **[-2.246, -1.025]**. The Hoeffding sensitivity interval was [-7.630, 4.374] points.

The conditional question interval favors continuation at this endpoint. These intervals do not establish equivalence. The question analysis uses 2,048 shared identities, preserving the complete three-seed vector; 6,144 seed-question outcomes are not independent sampling units.

| Seed | Rollback correct | Continuation correct | Difference, pp | Discordant pairs | Exact McNemar p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 1173 | 1867 | 1890 | -1.123 | 83 | 0.0152322 | 0.0152322 |
| 1271 | 1852 | 1894 | -2.051 | 66 | 1.69449e-07 | 5.08348e-07 |
| 1379 | 1866 | 1901 | -1.709 | 85 | 0.000186799 | 0.000373599 |

Every seed-specific accuracy denominator is 2,048. The three addition tests form one secondary Holm family.

![Frozen primary endpoint](primary_endpoint.png)

### 4.1 Fresh baseline and recovery eligibility

| Seed | Clean minus faulty, pp | 95% question interval | Pre-fault minus faulty, pp | 95% question interval |
| --- | --- | --- | --- | --- |
| 1173 | 11.670 | [10.010, 13.379] | 10.303 | [8.301, 12.305] |
| 1271 | 11.133 | [9.473, 12.842] | 10.010 | [8.057, 12.012] |
| 1379 | 8.105 | [6.592, 9.668] | 7.031 | [5.176, 8.838] |

The clean-control gap and change from the model’s own pre-fault state answer different questions. The restored round-zero checkpoint supplies the latter baseline through fresh responses.

All three fresh clean-minus-faulty gaps exceeded five points, so the operational recovery criterion was eligible for assessment.

| Seed | Strategy | Status | First qualifying check | Confirmation check | Censor round |
| --- | --- | --- | --- | --- | --- |
| 1173 | Corrected continuation | right_censored | NA | NA | 30 |
| 1173 | Full-state rollback | operationally_recovered | 0 | 20 | NA |
| 1271 | Corrected continuation | right_censored | NA | NA | 30 |
| 1271 | Full-state rollback | operationally_recovered | 0 | 20 | NA |
| 1379 | Corrected continuation | operationally_recovered | 10 | 30 | NA |
| 1379 | Full-state rollback | operationally_recovered | 0 | 20 | NA |

Operational recovery requires three consecutive scheduled checks within five points of simultaneous clean accuracy. A reported first check at zero is immediately after restoration; a first check at ten bounds onset to (0, 10]. Confirmation is separate from onset. These pointwise checks do not establish simultaneous equivalence or permanent recovery.

![Observed addition trajectories](addition_trajectories.png)





### 4.2 Prespecified supporting results

| Quantity | Estimate, pp | 95% conditional question interval |
| --- | --- | --- |
| Continuation time-averaged deficit below clean | +3.887 | [2.951, 4.823] |
| Rollback time-averaged deficit below clean | +1.137 | [0.594, 1.693] |
| Never-corrected time-averaged deficit below clean | +15.872 | [14.133, 17.614] |
| Rollback minus continuation in time-averaged deficit | -2.751 | [-3.809, -1.714] |
| Final never-corrected minus clean addition accuracy | -18.717 | [-20.589, -16.845] |
| Final rollback minus continuation subtraction accuracy | -0.667 | [-1.090, -0.244] |

The time-averaged deficit uses the fixed normalized trapezoid weights 1/6, 1/3, 1/3 and 1/6 at rounds 0, 10, 20 and 30. Negative values are retained. Its paired strategy contrast includes the immediate restoration effect. These secondary intervals are pointwise and do not carry a familywise significance claim or replace the primary endpoint.

![Time-averaged performance deficits](time_averaged_deficits.png)

### 4.3 Measured incremental costs

| Seed | Branch | Updates / 30 rounds | Training tokens | Generation + update, min | Recorded round time, min | Evaluation, min |
| --- | --- | --- | --- | --- | --- | --- |
| 1173 | Clean | 15 | 16,344 | 4.55 | 4.56 | 6.69 |
| 1173 | Never corrected | 8 | 16,322 | 4.06 | 4.06 | 6.94 |
| 1173 | Corrected continuation | 25 | 16,360 | 4.91 | 4.91 | 6.93 |
| 1173 | Full-state rollback | 24 | 16,429 | 5.15 | 5.16 | 6.91 |
| 1271 | Clean | 17 | 16,310 | 4.82 | 4.83 | 6.95 |
| 1271 | Never corrected | 7 | 16,300 | 4.02 | 4.03 | 6.96 |
| 1271 | Corrected continuation | 21 | 16,314 | 4.94 | 4.94 | 6.94 |
| 1271 | Full-state rollback | 22 | 16,399 | 5.18 | 5.18 | 6.94 |
| 1379 | Clean | 22 | 16,319 | 5.05 | 5.06 | 6.91 |
| 1379 | Never corrected | 9 | 16,314 | 4.10 | 4.10 | 6.89 |
| 1379 | Corrected continuation | 24 | 16,312 | 4.89 | 4.89 | 6.87 |
| 1379 | Full-state rollback | 23 | 16,433 | 5.07 | 5.07 | 6.93 |

Generation and update time are shown together as one component summary. Recorded round time is an alternative summary and must not be added to those components. Evaluation is counted once per call. These totals omit setup, restore, export and the already incurred original history. Equal rollout rounds do not imply equal tokens, updates or elapsed time.

![Measured incremental resource use](measured_costs.png)



## 5 Separate inference measurement

A separate study recorded 1,280 responses from sixteen model implementations on eighty shared questions, without training those implementations. Four implementations received false credit under strict scoring. A post-hoc marker-only relaxation increased false awards from eighteen to fifty-four on the same saved responses. Zero false credit can reflect correct answers, rejected formatting or output-budget censoring. It is not evidence of resistance to faulty training, and this inference audit is not a sixteen-model recovery experiment.

## 6 Discussion

The late study adds an informative recovery-eligible setting after the original gate failed. All three fresh clean-control gaps exceed the threshold, and all own-baseline differences are positive. The fixed late endpoint favors continuation under the conditional question bootstrap. The wider Hoeffding interval crosses zero, and all claims remain limited to the selected histories and question generator.

Rollback's lower time-averaged deficit and earlier three-check confirmation answer a different question from final accuracy. Immediate restoration brings its trajectory close to clean early, while continuation improves during the repair period. Two continuation histories are censored under the three-check criterion even though they finish above rollback. Censoring therefore does not mean irreversible failure or lower endpoint competence.

The design fixes additional rollout rounds, not training tokens, optimizer updates or wall time. Costs are measured rather than assumed equal. Full-state restoration changes retained training depth and several state components together. It cannot establish an optimizer-specific explanation. A causal account of those components would require separately authorized interventions.

The main limits are one small model, synthetic arithmetic, one fault family and three source histories selected after prior results. Fresh questions do not remedy selection of histories or establish new-seed generality. The two intervention studies cannot be pooled as independent replications. The contribution is a bounded distinction between final accuracy, recovery eligibility and the observed path of repair, supported by complete auditable records.

## 7 Reproducibility and individual contribution

The late run completed on 1 December 2026 at 13:04 Eastern. The official archive has 234,806,036 bytes and SHA-256 346dde1f2c50430cedf75f3d10c40466ffde021aa5d8002deb5c341f5606b393. All 94 archive entries passed CRC verification after download through the private Drive control. Local replay reproduced all seven frozen tables and the analysis receipt byte for byte. Independent rescoring of every late evaluation and training response reproduced the audit byte for byte with zero disagreements. Reanalysis made no model calls or training updates.

Preparation SHA-256 is a0eb806f8d3cc9dd4a098d8a7eeadea0b0f022f59d517cb7a08d94b63b3c0f79. Runtime verification before generation bound Python 3.13.16, torch 2.14.1+cu130, the pinned package set and Tesla T4. The preflight matched evaluation batch sizes on old questions at all six source checkpoints; it does not prove invariance on every possible question. Original inputs and frozen sources remain unchanged.

Ishan Shivansh Bangroo is the sole author. The project contribution comprises experiment implementation, evaluation, analysis and reporting. This manuscript reports completed results and does not claim a new optimization algorithm. The original manuscript remains available with its more extensive development and inference diagnostics.

## References

[1] Kazuki Egashira et al. 2026. Delay, Plateau, or Collapse: Evaluating the Impact of Systematic Verification Error on RLVR. https://arxiv.org/abs/2605.02909

[2] Sheng Lu et al. 2026. Online Environment Repair for Coding Agents. https://arxiv.org/abs/2611.32037

[3] Chuanyu Qin et al. 2026. Learning from the Near Future: Temporal Self-Distillation for RLVR. Version 2. https://arxiv.org/abs/2604.20733
