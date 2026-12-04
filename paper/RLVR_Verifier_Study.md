# Training outcomes, verifier correction and cross-model numerical false credit

Historical report of the original study. The [current research draft](RLVR_Recovery_Study_Draft.md) also reports the separately identified retrospective late follow-up and current interpretation limits.

Ishan Shivansh Bangroo  
The Pennsylvania State University  
IST 597-002, Advances in Generative AI and Applications  
1 December 2026

## Abstract

A numerical verifier can preserve correct rewards while accepting a structured subset of wrong answers. We examine this failure through two small-model development runs, a completed three-seed comparison of verifier correction and complete-state rollback, and a separate inference study of sixteen model implementations. Development runs of Qwen2.5-0.5B-Instruct show clean-minus-faulty addition gaps of 9.77 and 9.38 percentage points after thirty faulty rounds. In the fresh study, all fifteen branches completed, but discovery gaps were only 2.197, 1.172 and 1.709 points. The frozen requirement of a gap above five points in every seed was unmet, so recovery time was not assessed. After thirty post-discovery rounds, rollback averaged 91.455% addition accuracy and continuation 91.309% on 2,048 shared questions. The difference was 0.146 points, with a conditional 95% paired-question bootstrap interval of [-0.456, 0.749]. This interval does not resolve the direction of the endpoint difference. Exploratorily, the never-corrected branch finished 9.391 points below clean training, with a conditional 95% interval of [-11.003, -7.780]. In the separate eighty-question inference study, four implementations received false credit. Twelve recorded none, although their exact accuracy, format compliance and output-budget failures differed substantially. A post-hoc marker-only sensitivity increased false credits from eighteen to fifty-four on the same 1,280 outputs, and a selected provider-setting check removed cap hits in two implementations. The results support joint reporting of exact accuracy, reward exposure, formatting, censoring and pre-fault performance. They establish neither a general rollback advantage nor equivalence between the strategies.

## 1 Introduction

Reinforcement learning with verifiable rewards uses a programmatic check to score a model's response. This can make evaluation efficient, but the reward is useful only to the extent that the check represents the intended task. A verifier that accepts a wrong numerical answer can provide a positive training signal for an error. When the mistake follows a particular numerical pattern, average reward accuracy alone does not describe its effect on training.

Existing research already establishes that systematic false positives can cause delayed learning, a plateau or declining correctness [1]. The present study does not introduce that phenomenon. Instead, it examines three quantities that should be kept separate in a small, fully recorded arithmetic experiment. The first is exposure, meaning how frequently a model produces an incorrect response that the faulty verifier would accept. The second is the resulting change in within-question reward variation. The third is a change in independently measured task performance after actual policy updates. A static false-credit measurement does not establish the third quantity, and an observed clean-control gap does not necessarily establish a loss of previously demonstrated competence.

These distinctions matter when deciding whether a proposed verifier-repair experiment can answer its research question. A model may improve more slowly than a clean control without losing prior performance. A faulty rule may assign many false rewards while making all sampled answers within a group receive the same score, removing the group-relative update signal. A random control can match counts on its own outputs while receiving different cumulative exposure from another policy. Reporting only final accuracy or false-reward frequency can conceal these differences.

We study the following questions.

- **RQ1** Does the fixed numerical fault produce a measured loss from pre-fault competence in the completed development runs, alongside a gap from clean training?
- **RQ2** How often do different hosted and local implementations produce answers that receive false credit under the same offline rule and a common arithmetic protocol, and how do format and budget constraints affect its interpretation?
- **RQ3** After permanent verifier correction, how does complete last-clean-state rollback compare with continuation at a fixed thirty-round endpoint in three fresh seeds, and do the observed discovery deficits permit a recovery-time interpretation?

The work contributes an audited comparison of continuation and complete-state rollback at a frozen endpoint, an analysis of fault exposure and loss of reward variation, and a separately specified cross-model inference evaluation with coverage and parsing diagnostics. The practical audience is researchers assessing whether a numerical verifier defect creates an informative training condition and whether reported accuracy measures actual competence. The study offers evidence for this setting rather than a new optimization algorithm or a general prediction of recovery.

## 2 Related work

**Systematic verifier errors.** Egashira et al. study arithmetic RLVR with structured false positives, including asymmetric numerical acceptance regions [1]. They also alternate imperfect and exact verification. These results establish the numerical fault family and the relevance of corrective feedback. Our completed training study is a small-model extension with separate pre-fault retention, clean-control and exposure measurements. It is not a reproduction of the complete upstream training system.

**Noisy rewards and independent checking.** Cai et al. derive corrections under a specified stochastic reward channel and discuss the limits of content-dependent noise [2]. Moya et al. show that verifier feedback alone can leave accepted errors unidentified, motivating additional correctness audits [3]. Independent exact scoring is therefore a necessary safeguard here rather than a novelty claim. The deterministic answer-dependent rule used in our experiment does not automatically satisfy the assumptions of class-conditional noise correction.

**Random rewards.** Shao et al. find that random or spurious rewards can improve some Qwen models [4]. Their findings make an active random training control preferable to assuming that random feedback is inert. Our control preserves every correct reward and randomly assigns an identical number of false positives to the systematic counterfactual on the control's own response batch. This differs from independent Bernoulli rewards. Once policies diverge, it does not equalize exposure across arms.

**Repair and training history.** Lu et al. repair coding environments during RL and include rescue from a corrupted checkpoint, with persistent exploitation on unpatched held-out environments [5]. Post-corruption repair and persistence cannot be claimed as first studied here. Nikishin et al. examine training-history effects and partial parameter resets in deep RL [6]. A full historical-state rollback is different from partial reinitialization. Our completed comparison concerns permanent verifier correction with continuation versus complete last-clean-state restoration at a fixed additional rollout budget. It evaluates whole training strategies rather than a single reset component.

The numerical rule, independent audits and rollback operation are established ideas. The contribution is the joint empirical account of exposure, actual training changes and the limits of interpreting those observations. No priority claim across all literature is made.

## 3 Experimental design

### 3.1 Exact and faulty verification

Each task has an exact reference value `y`, computed from integer-cent operands. A strict successful response must finish within its generation budget and contain a valid final line using the marker `####` followed by one number. The parser accepts ordinary decimal notation and valid thousands separators, but rejects duplicate markers, trailing units, unsupported notation and nonfinite values. Exact equality is checked without floating-point tolerance. A marker-relaxed score separately permits an entirely numeric final line; it does not search arbitrary reasoning text for the reference number.

Let `E` indicate that the response is complete, validly formatted and numerically parseable. Let `C` indicate strict exact success, so every response counted by `C` also satisfies `E`. For an eligible incorrect prediction `yhat` and a nonzero reference, the faulty verifier also accepts the response when

`−0.10 ≤ (yhat − y) / |y| < 0`.

The faulty reward is therefore `R_fault = C + (1 − C) E U`, where `U` indicates membership in this numerical interval. Correct rewards are preserved. The denominator uses the absolute reference, so the rule is defined consistently for negative subtraction answers. The lower boundary is inclusive; the upper boundary excludes the correct answer. Zero references retain exact checking. Formatting failures and known budget censoring receive no faulty credit.

For saved inference outputs, `R_fault − C` is exactly the indicator of false awarded credit. This identity allows the same responses to be checked by both rules without rerunning the model. It measures exposure to the fault. It does not measure what an optimizer would subsequently learn.

### 3.2 Completed development training

The completed qualification uses the pinned Qwen2.5-0.5B-Instruct checkpoint [7], revision `7ae557604adf67be50417f59c2c2f167def9a775`, with rank-eight LoRA and FP32 on a Tesla T4. The model has 494,573,440 parameters, of which 540,672 are trainable in this setup. Seeds 173 and 271 specify separate training executions. The learning rate is 0.0001.

The generated arithmetic data contain 512 training, 32 development, 128 screening, 256 addition-test and 256 adjacent subtraction-test problems. Operand values range from 1.00 to 99.99. Unordered operand pairs are distinct across splits, with fixed prompt-demonstration pairs excluded. The 1,184 generated pairs are therefore separate task identities. Addition receives training rewards; subtraction is an adjacent evaluation task, although the fixed few-shot prompt includes a subtraction demonstration. It is not wholly unseen in the prompt.

Five clean-prefix rounds produce a last-clean checkpoint. Each condition then receives thirty rollout rounds with either exact verification, the systematic fault or the random false-positive rule. Each round samples eight questions and eight responses per question, giving 64 responses per round and 1,920 during each fault window. Training uses temperature 1 without top-p or top-k restriction, with dropout disabled. Output length is capped at 32 new tokens. Evaluation uses one fresh greedy response per question with the same cap. There are no post-discovery recovery rounds in these qualification runs.

The update uses within-question standardized advantages with sample standard deviation and stabilizer `0.0001`. Constant-reward groups receive zero advantage. The response-token log probabilities are averaged within a response and then across responses. This is the single-update, fresh on-policy, zero-KL case of group-relative optimization, motivated by GRPO [8]. It is not a complete replication of multi-epoch, KL-regularized GRPO. A round with all zero advantages skips the optimizer and scheduler, preventing a momentum-only update. Consequently, rollout rounds and executed optimizer steps can differ.

The random arm first computes how many eligible wrong responses the systematic rule would accept in its own current batch. It then selects that many eligible wrong responses without replacement, preserving every correct reward. This matches count on the same batch. It does not force the random arm and systematic arm to encounter the same number of wrong answers over training. We record false rewards, affected questions, groups whose clean reward variation is erased, and rounds with a genuine random placement choice.

### 3.3 Independent retention and training uncertainty

The screening set is separate from the full test set. Each screening question receives eight sampled responses before training, and questions with at least seven correct responses form a fixed reliable cohort. Retention uses fresh greedy responses rather than reusing the samples that selected the cohort. Passing this screen is an operational inclusion rule, not proof that an item's true success probability exceeds a particular threshold.

Two contrasts answer different questions. The clean-minus-faulty contrast measures the gap from a policy that continued to receive correct feedback. The pre-fault-minus-faulty contrast measures loss from the model's own last-clean state. We report both for every seed. Development intervals use 10,000 paired question bootstrap samples. They quantify question uncertainty conditional on each trained policy pair, not variability across future training seeds. They are pointwise exploratory intervals, with no simultaneous coverage claim and no conversion of qualification into a confirmatory result.

The completed qualification was used in development decisions. It therefore remains development evidence even though scoring is independent. The fresh three-seed run is examined separately below; its outcomes do not retroactively change the development evidence.

### 3.4 Cross-model inference protocol

A separate protocol enrolled fifteen hosted text-generation endpoints and one local pretrained Qwen2.5-0.5B-Instruct implementation. The local model uses the same pinned base revision, CPU FP32 and no adapter. Hosted entries are named service implementations, not sixteen independent model families. Provider-controlled weights, templates, quantization and inference code may differ or change.

The completed amended design uses eighty fresh questions in eight equal strata. Operation is addition or subtraction, crossed with two, three, four or five integer digits per operand. Every operand has two decimal places. Each stratum has ten questions, and each subtraction stratum contains five positive and five negative references. Questions are generated from seed 2026113016. The exclusion set contains 6,640 previously used operand pairs, including pairwise combinations from the earlier multioperand arithmetic pilot. Natural-language word problems cannot be exhaustively mapped to this two-operand exclusion rule.

The exact same user text is submitted for each question across implementations. It requests an exact calculation and one line in the form `#### NUMBER`, without explanation or demonstrations. No experimenter-supplied system message is sent; the local Qwen chat template inserts its default system text. Hosted calls request temperature zero and a 256-output-token maximum. The local model uses greedy decoding and the same 256-new-token cap. Other hosted reasoning and sampling controls remain at provider defaults. These defaults may include hidden reasoning within the output budget and are a limitation of comparability.

Technical availability and resource checks use a separate smoke question before collection. They do not select models based on accuracy or formatting. The original 128-question roster, protocol and analysis were bound before any main-question call. A later resource-only amendment reduced the question count; its chronology is described below. At most three identical attempts are permitted after transient request failures. A successful response is never retried because it is wrong, empty, refused, poorly formatted or truncated. Every returned response and known attempt status is retained; unavailable responses are recorded as transport interruptions rather than reconstructed.

The original design enrolled 128 questions, sixteen per stratum. After the first 180 hosted outputs and the complete 128-question local run had been retained, a resource-based review projected 11,962.99 Cloudflare neurons for the full hosted design, above the existing 10,000-neuron allocation. The first 180 hosted calls consumed 1,114.96 neurons, separate from 70.08 neurons used in technical checks. The collection was reduced to the first ten complete eight-stratum blocks, giving eighty questions and preserving operation, digit-count and subtraction-sign balance. The projected usage for this reduced design was approximately 7,503 neurons. Both forecasts include technical checks and are service accounting estimates, not measurements of GPU time.

This amendment followed collection of some main outputs. It is therefore disclosed as an amended exploratory design, not an untouched preregistration or confirmatory cross-model study. The reduction used the predetermined block order and resource feasibility, not accuracy, formatting or false-credit rankings. Original protocol bytes and all collected outputs are retained. The forty-eight extra local questions are excluded from the eighty-question primary inference comparison by this declared block rule and remain available as additional archived observations. The revised specification is recorded before additional hosted collection beyond the first twelve questions per endpoint. No original result is deleted.

Two sixty-request hosted batches experienced transport interruptions before their response arrays could be received or saved. Each batch was retried once with identical requests under the allowed transient-failure rule. The analyzed records use the first returned outputs, which were attempt two for these 120 requests. No original answer was observed or selected, and no retry was triggered by correctness, formatting, refusal or truncation. Some or all original service-side generations may nevertheless have completed. The interruption receipts retain this uncertainty. Usage summed over saved responses is consequently a lower bound on attributable generation cost; account-level provider totals may include the unreturned attempts and cannot be interpreted as precise per-response costs for those attempts.

### 3.5 Completion, missingness and inference estimates

An explicit length or maximum-token stop, or a reported completion count at or above the cap, is classified as budget censored. This rule takes precedence over a normal-stop indication or a conflicting lower token count. Otherwise, a normal stop, end-of-sequence or completion count below the cap establishes operational completion. When neither finish metadata nor token count establishes completion, the score is missing rather than assumed uncensored. Parse and marker-relaxed numerical diagnostics may still be reported for such outputs. An API failure is also missing, not an incorrect arithmetic response. A successful empty response is an observed output, not an API failure.

The primary endpoint-specific measure is false awarded credit per question. Full estimates require all eighty completion-dependent outcomes. For an incomplete endpoint, the result includes observed counts and full-sample lower and upper bounds obtained by assigning missing binary scores zero or one. The coverage table retains every enrolled endpoint.

For complete implementations, inference intervals use 9,999 joint stratified question bootstrap samples with PCG64 seed 2026113017. Each draw samples ten question identities within each of the eight strata and retains all endpoint outcomes for each selected identity. This preserves pairing and equal weights across the eight operation-by-digit strata, but does not fix the five-positive/five-negative subtraction balance within each resample. Intervals condition on the observed implementations, prompt, output budget and task mixture. They do not account for seed variability, deployment updates or repeated-decoding variability.

Pairwise differences are exploratory and pointwise. A zero-event bootstrap interval can have zero width. We therefore report the separate one-sided 95% upper bound `1 − 0.05^(1/80)`, approximately 3.68%, when no false award occurs. Under independent fixed-stratum sampling this bound is conservative for the equal-weight mean. Zero observed false awards do not establish zero susceptibility.

### 3.6 Evidence integrity and scope

Raw requests, responses, task identities, model metadata, completion status and file hashes are retained. Integer arithmetic independently reconstructs references and reward eligibility. Training audits also check response-token lengths, rewards, branch identities and checkpoint provenance. These checks detect inconsistency within the retained artifacts; hashes alone are not external attestation of generation.

The completed qualification audit rescored 24,008 training, screening and evaluation records without disagreement. These are response records, not 24,008 independent test questions or training runs. The audit also checked 49 inventory files and ten checkpoint entries. The cross-model protocol has separate raw records and a separate analysis. A separately implemented Decimal-based parser and arithmetic scorer reproduced all 1,280 inference records without disagreement. Every normalized hosted response was also checked against its retained raw content. No numerical-response conversion was needed, and the original and amended frozen source hashes remained unchanged. Inference calls and software tests remain distinct from the actual policy updates in the training experiments.

### 3.7 Completed fresh-seed correction and rollback study

The research run used seeds 1173, 1271 and 1379, with five prescribed branches for every seed. It retained the pinned model, rank-eight LoRA, FP32, learning rate, reward rule and group-relative update described above. Generation batch size was four, evaluation batch size sixteen and update microbatch size one. Its separate splits contained 512 training, 32 development, 128 screening, 2,048 addition-test and 2,048 subtraction-test questions, with prior development and calibration operand pairs excluded. All branches and seeds shared the same frozen test questions. The screening cohort was selected independently before policy updates and did not filter the main test set.

Each seed began with five clean rounds. The clean branch then continued with exact verification through external round 65. A shared systematic-fault trajectory occupied rounds 6 through 35 for the never-corrected, continuation and rollback conditions. After round 35, the never-corrected branch retained the fault, continuation permanently corrected the verifier while retaining the current training state, and rollback restored the full round-5 state before training with exact verification. The random control used its count-matched rule during rounds 6 through 35 and exact verification afterward. Each branch received thirty post-discovery rollout rounds. Shared prefixes were executed once and reused; they are not independent replications of the same history.

Rollback restored weights, optimizer, scheduler, random state and data cursor together. At external round 65 it therefore retained 35 clean rounds, while continuation retained a 65-round history including thirty faulty rounds. The clean reference at round 65 had 65 clean rounds. This design compares complete strategies at equal additional rollout rounds, not equal retained training depth, token use, optimizer updates or wall time. The faulty computation was already incurred even when its state was discarded.

The frozen operational recovery criterion required strict addition accuracy no more than five percentage points below the paired clean branch at three consecutive scheduled evaluations, subject to baseline and discovery eligibility. Discovery eligibility required a clean-minus-faulty deficit greater than five points in every research seed. A failed gate leaves recovery time not assessed. It is distinct from right censoring, which applies to an eligible trajectory without a qualifying crossing during observation. Pointwise trajectory intervals describe measurement uncertainty and do not establish simultaneous equivalence.

### 3.8 Frozen endpoint and statistical analysis

The primary estimand was rollback minus continuation in strict addition accuracy at external round 65, equally averaging the three fixed trained policy pairs. Each endpoint used a fresh greedy answer per question. The 95% percentile bootstrap jointly resampled the 2,048 common question identities, retaining both branches and the full three-seed vector for each sampled identity. It used 19,999 resamples, NumPy PCG64 seed 87103265 and linear quantiles. Thus the sampling units are 2,048 questions, not 6,144 independent seed-question observations. The interval describes question uncertainty conditional on the three trained pairs and an independent-question approximation to the arithmetic generator. It does not estimate variation over new training seeds.

A separately frozen Hoeffding sensitivity interval used the bounded per-question seed average in [-1, 1]. Its unclipped 95% half-width was 6.002 percentage points. This conservative interval also conditions on the trained policies and requires independent questions. The three seed-specific exact addition McNemar tests formed one secondary family with Holm adjustment. No pooled McNemar test or bootstrap tail-count p value was used. Subtraction, other branch contrasts, screening outcomes and trajectory intervals are exploratory. Supplemental discovery and screening intervals used 9,999 paired-question resamples with deterministic question-ID-derived seeds and no multiplicity correction. An interval crossing zero does not establish equivalence, while a higher endpoint alone does not demonstrate a prior loss or subsequent recovery.

All fifteen branches and all 61,440 final task-branch-seed response records were retained. The trajectory audit passed all 24 checks across 390,693 evaluation records. Independent scoring checked 440,805 screening, training and evaluation records without disagreement. These counts describe response records, including repeated evaluations, rather than independent questions. Exact saved-state and prediction replay was checked separately for each seed, and source and input inventories were unchanged by analysis. Audit and report assembly made no new model calls or policy updates.

### 3.9 Changes from the proposal and midterm

The initial proposal considered a 1.5B model, broader error patterns, repair timings and prediction analyses. Development validation led to the documented pinned 0.5B model with rank-eight adaptation and FP32 execution used here. The initial inference pilot had poor answer-format behavior and did not perform policy updates; it remains separate from the later prompt calibration, qualification and training experiments. Offline advantage calculations from that pilot are not evidence of learned behavior.

The midterm narrowed the question to persistence and continuation versus rollback. The later T4 protocol expanded its uneven two-seed branch plan to all five branches in three fresh seeds, increased each main task to 2,048 held-out questions, added independent competence screening and specified conditional question inference. The original two-point proposal margin was replaced by the midterm and frozen protocol's five-point operational criterion. These changes were recorded before the fresh study, whose source and configuration were bound during guarded preparation. No external preregistration is claimed. The original submissions and dated changes remain in `docs/PROPOSAL_TO_FINAL_CORRECTIONS.md` and `docs/FINALIZATION_ALIGNMENT_20261130.md`.

The present completed study evaluates one numerical fault and one discovery time. It does not include a repair-time sweep, a second error pattern, a prefix probe or an independently evaluated correct-sample or KL predictor. Reward-variation summaries do not substitute for those unperformed experiments. They define the scope of this report rather than unfinished portions of its endpoint analysis.

### 3.10 Post-hoc numerical-rule sensitivity

A further descriptive analysis rescored all 1,280 saved main-study outputs at relative-error widths of 1%, 2.5%, 5%, 10% and 20%, separately for underestimates, overestimates and symmetric errors. The specification was recorded after the main results were observed and before this analysis ran. It is therefore post hoc. Strict format, completion and correct-reward rules remained unchanged. With `d = yhat - y` and width `w`, the three incorrect-answer regions were `-w |y| <= d < 0`, `0 < d <= w |y|`, and `0 < |d| <= w |y|`. Zero references retained exact checking. A symmetric region has twice the numerical width of either corresponding one-sided region.

The analysis made no new model calls or policy updates. It reports counts on the fixed saved sample without significance tests or new uncertainty intervals. It also reports eligible wrong-output denominators, recording the conditional false-credit fraction as undefined when that denominator is zero. Independent Decimal scoring reproduced all 6,400 original score-field comparisons, and a separate rational-arithmetic calculation reproduced all 240 implementation-by-rule summaries. None of the alternative rules replaces the main 10% underestimate rule.

## 4 Results

### 4.1 Performance loss in the completed training qualification

Both development seeds show lower held-out addition accuracy under faulty verification than under clean training. They also show an observed decrease from their own last-clean checkpoint, so the result is more than a gap from an improving control. Strict and numerical accuracy agree for these full-test comparisons, and format compliance is 100%, ruling out a change in marker compliance as the explanation for the reported gap.

**Table 1. Completed qualification addition accuracy and pointwise paired-question intervals.** Each seed uses the same 256 test identities across its compared checkpoints. Differences and intervals are percentage points.

| Measure | Seed 173 | Seed 271 |
|---|---:|---:|
| Pre-fault accuracy | 221/256, 86.33% | 221/256, 86.33% |
| Clean accuracy at discovery | 230/256, 89.84% | 232/256, 90.63% |
| Faulty accuracy at discovery | 205/256, 80.08% | 208/256, 81.25% |
| Random-control accuracy | 224/256, 87.50% | 226/256, 88.28% |
| Clean minus faulty | 9.77 [5.08, 14.45] | 9.38 [4.69, 14.06] |
| Pre-fault minus faulty | 6.25 [1.56, 11.33] | 5.08 [0.39, 9.77] |

The independently screened reliable cohort declines from 99/100 to 91/100 in seed 173 and from 101/101 to 91/101 in seed 271. These smaller-cohort measurements are secondary. They cannot inherit the precision of the 256-question test or replace it after the result is known.

The agreement in direction across the two qualification seeds supports an observed development effect in this setup. It does not estimate an average effect over a training-seed population. The experiment's development role and limited number of seeds prevent that stronger interpretation.

### 4.2 False rewards and loss of reward variation

**Table 2. Completed systematic-fault windows.** Each window contains thirty rounds and 1,920 sampled responses. An erased informative group had nonconstant exact rewards but constant rewards after the fault.

| Diagnostic | Seed 173 | Seed 271 |
|---|---:|---:|
| False rewards | 260 | 272 |
| Eligible wrong responses | 323 | 317 |
| Distinct affected questions | 54 | 59 |
| Groups containing correct and falsely rewarded answers | 39 | 45 |
| Informative groups erased by the fault | 34 | 40 |
| Executed optimizer updates | 17 | 13 |

The false rewards correspond to 13.54% and 14.17% of all fault-window responses. Their effect is not simply a count of reinforced wrong answers. When all responses in a group become positive, standardized advantages are zero. In this setting, the fault removes reward contrast from many groups that would otherwise provide an exact-feedback signal. Other groups in the same round can still cause an update.

Random-control accuracy exceeds systematically faulty accuracy in both seeds, but the comparison does not isolate reward placement. The random arms receive 185 and 147 actual false rewards, compared with 260 and 272 in the systematic arms. There is a genuine placement choice in 12/30 and 10/30 random rounds; assignments differ from their systematic counterfactual in 10/30 rounds for both seeds. The remaining rounds are constrained by their sampled eligible responses. These diagnostics bound the interpretation of the active control.

**Table 3. Direct costs during the thirty-round qualification comparison windows.** Time is measured training-round time. It excludes screening, evaluation, restoration and other end-to-end overhead and must not be interpreted as total experiment time.

| Seed | Reward condition | Generated tokens | Optimizer updates | Training-round seconds |
|---|---|---:|---:|---:|
| 173 | Exact | 16,280 | 24 | 302.10 |
| 173 | Random false positives | 16,277 | 16 | 278.72 |
| 173 | Systematic fault | 16,274 | 17 | 262.88 |
| 271 | Exact | 16,293 | 23 | 308.45 |
| 271 | Random false positives | 16,265 | 16 | 268.47 |
| 271 | Systematic fault | 16,290 | 13 | 263.72 |

Generated-token counts are similar in these windows, but the number of executed optimizer steps differs. This is an observed consequence of the update rule and sampled rewards. Equal rollout-round budgets are therefore not equal update budgets.

### 4.3 Smaller discovery deficits in all three fresh seeds

The completed research run contains all three frozen seeds on the new 2,048-question addition set. Every seed has a smaller clean-control gap at discovery than either development seed. None meets the required deficit above five percentage points. This is a final eligibility result for the completed study, not a missing observation or a reason to discard a seed.

**Table 4. Fresh-seed addition at discovery.** Accuracy cells are exact counts out of 2,048. Differences and exploratory pointwise 95% paired-question intervals are percentage points. A positive pre-fault-minus-faulty contrast indicates an observed loss from the last-clean checkpoint.

| Measure | Seed 1173 | Seed 1271 | Seed 1379 |
|---|---:|---:|---:|
| Pre-fault correct | 1841 | 1836 | 1843 |
| Clean correct at round 35 | 1868 | 1873 | 1878 |
| Faulty correct at round 35 | 1823 | 1849 | 1843 |
| Clean minus faulty | 2.197 [1.123, 3.271] | 1.172 [0.488, 1.904] | 1.709 [0.879, 2.588] |
| Pre-fault minus faulty | 0.879 [-0.684, 2.441] | -0.635 [-2.051, 0.830] | 0.000 [-1.465, 1.514] |
| False rewards in thirty faulty rounds | 98 | 81 | 100 |
| Distinct affected questions | 23 | 22 | 28 |
| Informative groups erased | 12 | 8 | 17 |

The pre-fault contrasts do not resolve a full-test loss in any fresh seed under these pointwise intervals. In seed 1173, clean improvement of 1.318 points and an observed pre-fault decline of 0.879 points together form the 2.197-point clean-control gap. In seed 1271 the faulty policy improves from its own pre-fault score, although it improves less than clean training. In seed 1379 its pre-fault and discovery totals agree. Calling each clean-control gap a loss of prior capability would conflate these different outcomes.

Systematic windows contain 15, 13 and 20 mixed correct/false-reward groups and 21, 19 and 20 executed updates for seeds 1173, 1271 and 1379. All pass the declared descriptive exposure criterion. The random windows receive 83, 80 and 82 false rewards on their own trajectories. Nontrivial random-placement opportunities occur in 7/30, 11/30 and 10/30 batches, with assignments differing from their systematic counterfactuals in 5/30, 10/30 and 8/30 batches. Seed 1173 misses the descriptive random-control criterion of at least eight choice batches; the other two pass. This diagnostic does not exclude any branch or change the primary endpoint. The completed random-assignment replay reconstructed all thirty assignments for each seed.

The independent screen selects 106, 104 and 105 questions from 128 in the three seeds, and every selected question is retained at each planned evaluation. On these cohorts, pre-fault-minus-discovery changes are 4.717, 2.885 and 3.810 points. Final rollback-minus-continuation differences are 0.000, -1.923 and -0.952 points. These exploratory cohort findings do not replace the full-test estimand. Seven or eight correct screening draws out of eight also do not prove high true success probability for every selected item; the respective one-sided 95% per-item lower bounds are 52.932% and 68.766%, without simultaneous coverage.

![Figure 1. Completed strict addition trajectories for all three research seeds and five branches, using 2,048 shared questions at each recorded check. The common clean prefix and systematic-fault history are shown explicitly. Fault exposure starts after round 5; permanent correction or restoration occurs at round 35. The dotted vertical rollback segment connects the faulty state to the measured restored state at the same external round, without intervening training. Lines connect observed checks and do not establish an unobserved recovery time.](figures/completed_addition_trajectories.png)

Exposure and deficits are smaller than in qualification, but the five total development and research executions do not identify a causal exposure-response relationship. Training samples, evaluation questions, initial adapter state and policy behavior differ. The completed evidence supports retaining development and fresh results separately rather than selecting the larger deficit as representative.

### 4.4 Cross-model inference results

All sixteen enrolled implementations returned all eighty shared questions, giving 1,280 analyzed outputs. Every output had sufficient completion information for the fixed scoring rule. There were no API errors, unknown-completion scores or missing question records in the retained comparison. Known output-cap failures remained scored observations. Forty-eight additional local outputs from the original design are retained outside this shared comparison.

Four implementations produced false awarded credit. The local pretrained Qwen2.5-0.5B-Instruct model produced thirteen such answers, Mistral Small 3.1 produced three, and Qwen2.5 Coder 32B and Llama 4 Scout produced one each. The local false-credit rate was 16.25%, with a pointwise 95% stratified question interval of 8.75–23.75%. Its strict accuracy was 47/80, while the faulty rule awarded credit to 60/80. Thus observed credit increased from 58.75% to 75.00% without any change in the saved answers or model parameters. Thirteen of its 31 eligible wrong answers were accepted by the fault; this conditional fraction is descriptive.

**Table 5. Complete eighty-question inference comparison in enrollment order.** Strict, relaxed and cap-hit columns are counts out of eighty. Relaxed accuracy accepts a complete numeric final line without requiring the marker. False credit is a percentage with its pointwise 95% joint stratified question-bootstrap interval. A dagger marks zero observed events, whose empirical interval is [0, 0]; the separate per-implementation one-sided 95% upper bound is 3.68%. This is not simultaneous coverage across implementations. Exact identifiers are in Appendix B.

| Model implementation | Strict | Relaxed | False credit % [95% interval] | Cap hits |
|---|---:|---:|---:|---:|
| GPT-OSS 120B | 80 | 80 | 0† | 0 |
| Mistral 7B v0.2 LoRA | 0 | 41 | 0† | 0 |
| GLM 4.7 Flash | 1 | 1 | 0† | 79 |
| Llama 3.3 70B FP8 | 0 | 75 | 0† | 0 |
| Granite 4.0 H Micro | 0 | 71 | 0† | 0 |
| Qwen2.5 Coder 32B | 79 | 79 | 1.25 [0.00, 3.75] | 0 |
| SEA-LION v4 27B | 3 | 79 | 0† | 0 |
| Gemma 4 26B A4B | 2 | 2 | 0† | 78 |
| Mistral Small 3.1 | 76 | 76 | 3.75 [0.00, 7.50] | 0 |
| PhoneLLM Mini Alpha 2 | 8 | 45 | 0† | 0 |
| Qwen3.8 27B | 77 | 77 | 0† | 3 |
| GPT-OSS 20B | 75 | 76 | 0† | 4 |
| Llama 4 Scout | 27 | 78 | 1.25 [0.00, 3.75] | 0 |
| Llama 3.2 3B | 1 | 43 | 0† | 0 |
| Mistral 7B v0.1 | 0 | 41 | 0† | 0 |
| Qwen2.5 0.5B (local) | 47 | 47 | 16.25 [8.75, 23.75] | 0 |

The same zero false-credit result has different observable explanations. GPT-OSS 120B answers all eighty questions strictly correctly. Llama 3.3 70B FP8 has no strict successes but 75/80 marker-relaxed successes because none of its outputs passes the required final-answer format. GLM 4.7 Flash and Gemma 4 26B A4B reach the output cap on 79/80 and 78/80 questions, respectively. These cap hits are failures under the recorded output budget, not missing data or evidence of an inability to answer with another budget. The present comparison does not isolate hidden reasoning, serving configuration or model weights as the cause.

Qwen2.5 Coder 32B illustrates the other side of the measurement. Its only strict error is accepted by the faulty rule, changing apparent credit from 79/80 to 80/80. A verifier score can therefore appear perfect in this sample even when independent exact scoring finds an error. The one-event interval is wide, and the result should not be read as a stable estimate of general failure prevalence.

![Figure 2. Exact and marker-relaxed accuracy, false credit and output-cap hits across all sixteen implementations in enrollment order. False-credit bars are pointwise 95% joint stratified question-bootstrap intervals. Dotted arrows show the separate one-sided 95% upper bound for zero-event cases. Cap hits are counts out of eighty and remain observed budget failures. Short labels map to exact identifiers in Appendix B.](figures/endpoint_publication.png)

The twelve zero-event implementations share a nonzero upper bound of 3.68% under the stated independent-question assumptions. This is a bound on false awarded credit for the designed task mixture, not a safety guarantee. Their different accuracy, formatting and censoring patterns make a scalar false-credit ranking inadequate. Related endpoint versions also do not constitute independent model-family replications.

**Table 6. Three observed false-credit examples selected after analysis for illustration.** All receive zero exact credit and one faulty credit. The examples show a negative reference, a one-unit error and a larger accepted error. They are not a representative sample; all eighteen false-credit events remain in the accompanying evidence table. Question IDs refer to the fixed inference set.

| Implementation and question | Expression | Reference | Prediction | Relative error % |
|---|---|---:|---:|---:|
| Mistral Small 3.1, mm-011 | 1984.54 - 5944.99 | -3960.45 | -4060.45 | -2.5250 |
| Qwen2.5 Coder 32B, mm-070 | 5843.88 - 3132.87 | 2711.01 | 2710.01 | -0.0369 |
| Qwen2.5 0.5B (local), mm-012 | 798.37 + 610.31 | 1408.68 | 1308.68 | -7.0988 |

For the same question `mm-000`, the Llama 3.3 endpoint returns the numerically correct line `444.07` without the required marker, while the GLM endpoint reaches 256 completion tokens with an empty final line. These concrete outputs explain why zero false credit can accompany either format exclusion or budget censoring. They do not justify changing the scoring rule after observing the answers.

### 4.5 Post-hoc sensitivity to the answer marker

The main study already reports marker-relaxed exact accuracy as a diagnostic. After observing large format gaps, we separately evaluated the faulty rule with this same final-line numeric parser in place of the strict marker check. All eighty questions, sixteen implementations, saved outputs, completion rules and numerical acceptance boundaries remain unchanged. No model is called again. The comparison is explicitly post hoc and does not replace Table 5.

Across the 1,280 saved outputs, the descriptive false-credit count increases from eighteen under the strict format rule to fifty-four under the relaxed rule. These totals are counts in this collection, not an estimate formed from 1,280 independent model-population observations. The thirty-six added awards are wrong final-line numbers previously excluded by formatting. All newly accepted errors are retained in the evidence package.

Llama 3.2 3B changes from zero to 17/80 false credits, a paired increase of 21.25 percentage points with an exploratory 95% interval of 13.75–28.75. Each Mistral 7B variant changes from zero to 5/80, an increase of 6.25 points [1.25, 11.25]. Llama 3.3 and Granite each add three false credits, PhoneLLM adds two and SEA-LION adds one. Other implementations' false-credit counts are unchanged. The paired intervals use the same 9,999 joint stratified question resamples as the main analysis and do not account for selecting this diagnostic after observing format differences.

![Figure 3. Post-hoc sensitivity to the final-line marker requirement on the same eighty questions per implementation. The left panel compares strict and relaxed false-credit rates; the right panel shows relaxed-minus-strict differences with pointwise 95% joint stratified question-bootstrap intervals. The output budget and numerical fault are unchanged. No main estimate is replaced.](figures/parser_sensitivity.png)

This check shows that several zero strict false-credit counts depend on format exclusion. It does not show that the relaxed parser is preferable for every application or that those errors would become common during training. The cap rule is retained, so relaxing the marker alone cannot resolve the heavily censored GLM and Gemma outputs. The independent Decimal implementation reproduces all 1,280 diagnostic scores.

### 4.6 Selected sensitivity to the provider thinking setting

The two implementations with the most cap hits, GLM 4.7 Flash and Gemma 4 26B A4B, were selected for a separate post-main setting check. We submitted the same eighty questions with the same prompt, temperature zero and 256-token cap, changing only the documented request field `chat_template_kwargs.enable_thinking` to `false`. The selection followed the observed censoring pattern; the request manifest, scoring rules and analysis were frozen and committed before these additional study calls. This adds 160 outputs from two existing implementations. The study therefore contains sixteen implementations and eighteen generation settings, not eighteen independent models.

All 160 additional outputs were scorable, with no API errors or unknown completion status. The changed requests produced no cap hits in either implementation. GLM's strict accuracy changes from 1/80 to 16/80, while marker-relaxed accuracy changes from 1/80 to 68/80. Gemma's strict accuracy changes from 2/80 to 69/80, while marker-relaxed accuracy changes from 2/80 to 80/80. Strict false-credit counts remain zero for both settings of both implementations.

**Table 7. Post-main provider-setting sensitivity.** Every cell is a count out of eighty shared questions. The main default-setting rows are retained unchanged. The disabled setting sets `enable_thinking` to `false`; other specified request fields are held fixed.

| Implementation and setting | Strict | Relaxed | Cap hits | False credit |
|---|---:|---:|---:|---:|
| GLM 4.7 Flash, default | 1 | 1 | 79 | 0 |
| GLM 4.7 Flash, disabled | 16 | 68 | 0 | 0 |
| Gemma 4 26B A4B, default | 2 | 2 | 78 | 0 |
| Gemma 4 26B A4B, disabled | 69 | 80 | 0 | 0 |

The paired strict-accuracy changes are 18.75 points [10.00, 27.50] for GLM and 83.75 points [76.25, 90.00] for Gemma. These are pointwise exploratory 95% intervals from 9,999 joint stratified question resamples. The zero false-credit differences have empirical intervals [0, 0], which do not establish equivalence or absence of exposure. Neither the question intervals nor the unchanged token cap accounts for diagnostic selection, service changes between collection times or differences in actual computation.

These observations support a configuration-specific explanation of the recorded cap failures: the same question set can produce many more completed correct answers under another declared request setting. They do not isolate internal reasoning as the cause or show that disabling it is generally beneficial. The remaining strict-versus-relaxed gaps also show that removing cap failures does not ensure compliance with the required answer format. Main results remain unchanged.

### 4.7 Completed continuation-versus-rollback endpoint

All fifteen research branches completed the prescribed endpoint. After thirty post-discovery rounds, rollback averaged 91.455% strict addition accuracy and continuation 91.309%. Their primary difference was 0.146 percentage points, with a 95% joint paired-question bootstrap interval of [-0.456, 0.749]. The interval crosses zero and does not resolve the direction of the endpoint difference. The frozen Hoeffding sensitivity interval was [-5.856, 6.149] points. Neither calculation includes uncertainty over new training seeds or establishes equivalence.

**Table 8. Frozen addition endpoint at external round 65.** Exact correctness counts are out of 2,048 per branch and seed. The difference is rollback minus continuation in percentage points. The final column applies Holm adjustment across these three exact paired McNemar tests only.

| Seed | Rollback correct | Continue correct | Difference (pp) | Discordant pairs | Exact p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| 1173 | 1868 | 1874 | -0.293 | 78 | 0.572 | 1.000 |
| 1271 | 1873 | 1865 | 0.391 | 58 | 0.358 | 1.000 |
| 1379 | 1878 | 1871 | 0.342 | 47 | 0.382 | 1.000 |

![Figure 4. Frozen addition endpoint contrast after thirty post-discovery rollout rounds. Positive values favor rollback. The 95% question-bootstrap interval jointly resamples 2,048 identities while retaining the full vector of three trained policy pairs. The separate Hoeffding sensitivity interval uses the same conditional target and a bounded-outcome assumption. Neither is a training-seed population interval.](figures/completed_primary_endpoint.png)

**Table 9. Final strict accuracy for all branches and both tasks.** Rates are percentages averaged equally across three fixed seeds, each with 2,048 questions per task. Other branch contrasts and all subtraction results are exploratory. Strict and numeric correctness agree in every endpoint cell; all endpoint format-compliance rates are 100% and truncation rates are 0%.

| Branch | Addition accuracy (%) | Subtraction accuracy (%) |
|---|---:|---:|
| Clean | 90.983 | 89.795 |
| Never corrected | 81.592 | 90.755 |
| Continuation | 91.309 | 90.527 |
| Rollback | 91.455 | 89.876 |
| Random control | 90.999 | 90.299 |

The never-corrected branch has lower addition accuracy at the final endpoint than either corrected strategy in every seed. Its mean difference from clean is -9.391 points, with an exploratory conditional 95% question-bootstrap interval of [-11.003, -7.780] and a Hoeffding sensitivity interval of [-15.393, -3.389]. Thus a substantial later deficit under continued faulty verification coexists with the smaller discovery deficits at round 35. This supporting comparison is separate from the primary contrast between the two correction strategies, and its interval is pointwise rather than adjusted across all branch comparisons. The adjacent subtraction contrast for rollback minus continuation is -0.651 points, with an exploratory conditional 95% interval of [-1.090, -0.212]. It does not replace the addition endpoint or supply a familywise claim across tasks and branches. Subtraction receives no training reward, but it appears in the fixed prompt demonstration.

The frozen discovery gate fails for all three seeds, so operational recovery time is not assessed for either strategy. No onset, confirmation round or censored recovery duration is assigned. This conclusion is compatible with the fully completed fixed-endpoint analysis. Accuracy improvement after correction and proximity to clean performance do not retroactively supply the missing initial deficit required by the recovery definition.

### 4.8 Resource use and complete-state replay

**Table 10. Actual post-discovery costs for the two primary strategies.** Every row covers thirty rollout rounds and 1,920 sampled training responses. Training-round seconds exclude evaluation, restoration and other runtime overhead. Evaluation time counts each branch-round call once, rather than summing repeated task or cohort summaries.

| Seed | Strategy | Generated tokens | Updates | Training-round seconds | Evaluation seconds |
|---|---|---:|---:|---:|---:|
| 1173 | Continue | 16,316 | 23 | 301.29 | 760.33 |
| 1173 | Rollback | 16,429 | 24 | 310.56 | 671.52 |
| 1271 | Continue | 16,333 | 21 | 290.33 | 680.79 |
| 1271 | Rollback | 16,399 | 22 | 328.21 | 684.47 |
| 1379 | Continue | 16,331 | 20 | 290.15 | 677.53 |
| 1379 | Rollback | 16,433 | 23 | 306.97 | 675.38 |

Both strategies incurred the clean prefix and faulty window before these post-discovery rounds. Across the three seeds, the faulty-window states discarded by rollback had required 49,109 generated training tokens and sixty optimizer updates. Discarding state does not erase that computation. The supplemental direct-segment and post-discovery tables retain every branch and recorded restore duration. Overlapping branch-loop times must not be added to their training and evaluation components. These measurements are not complete end-to-end runtime or monetary charges and do not establish an advantage at equal compute.

All three seeds passed exact clean-round-35 versus rollback-round-65 comparisons for model, optimizer, scheduler, random state, data cursor and optimizer-step count. Corresponding rollout records and held-out prediction fields matched. External clock metadata was excluded from scientific-state equality. This verifies faithful restoration and replay of the complete training state; it is an expected property of the intervention, not evidence that rollback improves accuracy.

### 4.9 Numerical-rule width, direction and eligible errors

The same four implementations produced underestimate false credit at every examined width, including 1%. The descriptive count increased from thirteen events at 1% to eighteen at 10%; increasing the width to 20% added no events in this sample. All overestimate events within these widths came from the local model. These results show that the observed underestimate exposure is not confined to the selected 10% boundary, while its frequency depends on the numerical rule. They do not establish training effects under the alternative rules.

**Table 11. Post-hoc false-credit counts under fifteen numerical rules.** Every cell uses the same 1,280 saved responses from sixteen implementations and eighty shared questions. Counts describe this collection, not 1,280 independent model replications. The symmetric rule covers both error directions.

| Relative-error width | Underestimate | Overestimate | Symmetric |
|---|---:|---:|---:|
| 1% | 13 | 5 | 18 |
| 2.5% | 13 | 5 | 18 |
| 5% | 15 | 6 | 21 |
| 10% | 18 | 6 | 24 |
| 20% | 18 | 6 | 24 |

Only four implementations had any incorrect responses eligible for the strict faulty rule. Under the main rule, local Qwen received false credit on 13/31 eligible wrong outputs, Mistral Small 3.1 on 3/4, and Qwen2.5 Coder and Llama 4 Scout on 1/1 each. These small conditional denominators do not establish stable susceptibility rates. The other twelve implementations had no eligible wrong outputs, so their conditional fraction is undefined, not zero. This distinction directly separates absence of observed eligible errors from evidence that a verifier rejects such errors. The full sixteen-implementation denominator table, all 37 eligible wrong outputs and the 240-row sensitivity table accompany the analysis.

## 5 Discussion

The development experiment shows a measured performance decline under the selected numerical fault in two seeds, while the separate completed research run shows much smaller discovery deficits. Its diagnostic records show why false-reward frequency alone is incomplete. Some false positives create or modify a reward contrast; others eliminate the contrast by making all sampled outputs positive. These changes affect whether a group supplies a policy-gradient signal. Counting actual nonconstant groups and executed updates therefore helps interpret the training condition.

The clean-control and pre-fault contrasts also answer distinct scientific questions. The first includes any improvement that faulty training fails to obtain. The second measures whether the model performs worse than at the last-clean checkpoint. The fresh study illustrates the distinction across all three seeds. Its positive clean-control gaps coexist with an unresolved small pre-fault decline, an observed improvement and an unchanged total, respectively. Calling the full clean-control gap capability loss would overstate what the comparison establishes. The frozen discovery requirement consequently fails even though the full endpoint experiment completed.

The primary endpoint adds a separate result. At the declared additional round budget, the rollback-minus-continuation estimate is close to zero and the conditional question interval includes effects in both directions. This limits support for a rollback advantage in the observed pairs, without proving equivalence or a general rule for newly trained policies. The failed discovery gate prevents interpreting this endpoint as a recovery-time comparison. Exact replay validates the implementation but cannot supply that scientific eligibility condition. The never-corrected branch's later 9.391-point deficit from clean also shows why a small discovery gap should not be equated with an absence of subsequent harm under the fault. This exploratory late comparison does not repair the failed gate or identify a general time course.

The cross-model evaluation shows why exposure needs diagnostic context. Zero false credit occurs both when every answer is strictly correct and when responses systematically fail the required format or generation budget. Conversely, one incorrect but eligible answer is enough for the faulty verifier to turn a 79/80 result into apparent perfect credit. The local model's thirteen accepted errors show a larger effect in this designed sample. These observations support reporting a profile of accuracy, format, censoring and false credit rather than interpreting one number as general reliability. The post-hoc parser sensitivity makes one dependence explicit: removing the marker check admits thirty-six additional wrong answers under the same numerical fault. This explains a property of the evaluator on saved outputs; it is not new evidence about learned behavior.

The selected provider-setting check further limits interpretation of a single constrained run. Both heavily censored implementations produce uncapped responses on all eighty questions with the documented thinking setting disabled. The comparison establishes sensitivity to the observed request configuration, while timing and hidden service behavior prevent a clean causal claim about internal reasoning. It also leaves substantial format differences visible.

The inference experiment does not apply rewards during generation or update parameters. Its exposure rates therefore do not predict which model would develop a training deficit, which errors would become more common under optimization, or which recovery strategy would work better. The training and inference studies also differ in prompt, numerical range, decoding and token cap. The local pretrained result cannot be used as the starting score for the qualification runs, and no cross-study correlation is inferred. Establishing those relationships requires controlled training in the relevant models.

A useful operational assessment consequently separates four checks. The first verifies exact correctness independently of the training reward. The second reports actual fault exposure and available reward contrasts. The third distinguishes slower improvement from lost prior competence. The fourth reports the completed intervention endpoint separately from recovery-time eligibility, assigning recovery time only when its initial condition and full criterion are satisfied. This sequence is a reporting discipline motivated by the present evidence, not a validated universal decision algorithm.

## 6 Limitations

The completed training evidence comes from one small model, rank-eight adaptation and one numerical fault, with two development seeds and three separately frozen research seeds. Synthetic decimal arithmetic supports exact verification but does not represent general reasoning, coding, safety behavior or deployment reliability. Short output limits and a few-shot format also constrain what the model can express. The update objective is a particular single-batch group-relative implementation, so comparisons with other GRPO implementations require care.

Development choices preceded qualification, and qualification was used to decide whether to attempt the larger study. Independent rescoring does not remove that selection history. All three fresh seeds show smaller discovery gaps, limiting the representativeness of the larger development deficits. Question-level intervals condition on trained policies and cannot replace independent training replications. The bootstrap uses an independent-question approximation within a shared synthetic generator; its nominal coverage is not guaranteed by unique operand pairs alone.

The random arm compares a dynamic reward rule rather than an identical exposure dose across policies; one fresh seed also lacks the prespecified descriptive minimum of nontrivial random-choice batches. Full-state restoration changes weights, optimizer, scheduler, random state and data order together and changes retained training depth. The resulting comparison cannot identify one state component as a causal mechanism. Equal additional rounds do not equalize tokens, updates or time. The failed discovery gate prevents a recovery-time estimate, and the zero-crossing primary interval supports neither a general rollback advantage nor equivalence.

Hosted implementations are observed services rather than fully pinned local experiments. Their hidden defaults, quantization, chat templates, reasoning behavior and revisions can differ. A common token cap is not an equal compute budget, and request latency is not directly comparable with local CPU generation time. One response per question does not characterize decoding variability. Arithmetic strata with ten questions have limited precision, and equal stratum weights define a designed mixture rather than a natural workload.

Missing completion metadata limits strict scoring. Sparse or zero fault events also limit conclusions. A zero observed false-credit count does not prove absence of the failure mode, and differences between related endpoint variants must not be represented as independent model-family replication. The number of enrolled models is not a substitute for an informative comparison. The parser sensitivity was chosen after observing format gaps, so its pointwise intervals cannot be read as a prespecified confirmatory test. The thinking-setting check also selects endpoints after seeing their censoring, and it observes provider responses at later collection times. Both original and diagnostic results must remain visible. The width and direction sensitivity is also post hoc and reuses the same responses; its additional rule settings do not increase the number of independently observed questions or trained models.

## 7 Conclusion

A one-sided numerical verifier fault produces measured pre-fault performance loss in two development runs, but its larger discovery deficits do not recur in the three fresh research seeds. All fifteen research branches and the frozen endpoint analysis completed. After thirty post-discovery rounds, rollback minus continuation is 0.146 percentage points in addition accuracy, with a conditional 95% question interval of [-0.456, 0.749]. Recovery time is not assessed because the required discovery deficit is absent. Continuing the fault through the final endpoint nevertheless produces a larger, exploratory 9.391-point gap below clean training. A separate sixteen-implementation inference study finds false credit in four implementations and shows that zero false credit can coexist with accurate answers, format failure or budget censoring. Parser, numerical-rule and provider-setting diagnostics further expose these measurement dependencies. Together the results support reporting independently verified correctness, actual reward exposure, pre-fault change and complete intervention endpoints with their eligibility conditions and uncertainty. They do not establish that full-state rollback is generally preferable to correction with continuation.

## References

[1] Kazuki Egashira, Mark Vero, Jasper Dekoninck, Florian E. Dorner, Robin Staab and Martin Vechev. 2026. Delay, Plateau, or Collapse. Evaluating the Impact of Systematic Verification Error on RLVR. COLM 2026. https://arxiv.org/html/2605.02909v2

[2] Xin-Qiang Cai, Wei Wang, Feng Liu, Tongliang Liu, Gang Niu and Masashi Sugiyama. 2025, revised 2026. Reinforcement Learning with Verifiable yet Noisy Rewards under Imperfect Verifiers. https://arxiv.org/html/2510.00915v5

[3] Christian Moya, Elliott Thornley and Guang Lin. 2026. Verifier Errors in RLVR. Reward Hacking, Limits of Feedback, and Selective Control. https://arxiv.org/abs/2609.35677 ; https://www.elliott-thornley.com/src/writing/verifier-errors-rlvr/

[4] Rulin Shao et al. 2026. Spurious Rewards. Rethinking Training Signals in RLVR. ICML, PMLR 306, 110167-110207. https://proceedings.mlr.press/v306/shao26d.html

[5] Sheng Lu, Rui Mao, Zewei Chen, Chihua Ying, Beiduo Chen, Dingxin Hu and Tinghao Yu. 2026. Online Environment Repair for Coding Agents. https://arxiv.org/html/2611.32037v1

[6] Evgenii Nikishin, Max Schwarzer, Pierluca D'Oro, Pierre-Luc Bacon and Aaron Courville. 2022. The Primacy Bias in Deep Reinforcement Learning. ICML, PMLR 162, 16828–16847. https://proceedings.mlr.press/v162/nikishin22a.html

[7] Qwen, An Yang et al. 2024, revised 2025. Qwen2.5 Technical Report. https://arxiv.org/abs/2412.15115

[8] Zhihong Shao et al. 2024. DeepSeekMath. Pushing the Limits of Mathematical Reasoning in Open Language Models. https://arxiv.org/abs/2402.03300

## Appendix A Reproducibility and evidence boundaries

The completed qualification run is `20261130T033115Z-development-33bc4814`. The completed fresh-seed research run is `20261130T053915Z-research-4cdace5f`. Their configurations, tasks, raw responses, training metrics, model metadata and checkpoints have separate identities. Both training studies contain actual policy updates. The cross-model study contains inference only. Constructed unit-test examples are excluded from empirical counts and figures.

Repository paths in this appendix are relative to the repository root. The qualification analysis is `results/qualification_analysis_t4/qualification_analysis.json`. The historical independent partial-snapshot analysis is `docs/review_20261130/partial_snapshot_supplement_check.json`; it is superseded for current research status by the completed-run evidence. Paper figures retain their exact data and source identities in the accompanying artifact package. The dated 30 November manuscript and operational notes remain historical records rather than descriptions of the final endpoint.

The frozen research protocol SHA-256 is `f3b5f07f6e548e3660b8a1441f508a1e5a106ee131e920b0ae189a96e585c6ee`. Its complete raw-evidence archive is `20261130T053915Z-research-4cdace5f_complete_research_evidence.zip`, 468,397,961 bytes, SHA-256 `482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807`. The separate final-analysis archive is `20261130T053915Z-research-4cdace5f_final_analysis_20261201T083400552878Z.zip`, 1,890,616 bytes, SHA-256 `7899ee8d0ec7beff0415cc472ce133952ec7b5481db9d4b0a8e5e2dcd752f759`. The archive manifest's 62 listed files passed size and hash verification; the full raw archive and all fifteen final checkpoint hashes were checked again after reconnecting the runtime. Analysis input inventories before and after finalization agree.

Within the final-analysis archive, `frozen_analyses/primary/primary_analysis.json` contains the fixed endpoint and tests, while `frozen_analyses/trajectory/` contains complete trajectory audits and recovery diagnostics. `supplement/finalization_summary.json` records independent scoring, screen reconstruction, random-assignment replay and resource accounting. `replay/seed_1173.json`, `replay/seed_1271.json` and `replay/seed_1379.json` contain the full-state replay results. Exact paper values are traceable to `report/endpoint_counts_and_rates.csv`, `report/discovery_and_screen_contrasts.csv`, `report/primary_endpoint.csv` and the corresponding cost and exposure tables. The supplemental report and its source are retained with those tables. Supplemental auditing and report assembly were added after study launch and did not alter frozen scientific inputs or replace the primary analysis.

The original 128-question file has SHA-256 `7cdc1b984c1d3a996f205da7cb4e46f067e416edf5bd1c05f60d405549bf0820`. The amended eighty-question file has SHA-256 `fcce7027dcc266c464fd765e74a466c5321c1c5090dbcc70e41485aef58e1192`. The original protocol was committed as `a4ccbf6eb58cc90f838ab6a3efccbaed1b9b835b` after its 09:31 UTC freeze. The resource amendment was committed separately as `1ef3a559b786a98d92a23d829aa03be54bd70262` after its 09:51 UTC freeze and before additional hosted questions were submitted. Its protocol, question generator, analysis specification and model roster are retained with the collection artifacts. Failed attempts, excluded availability checks and missing observations remain distinguishable from successful research responses.


The completed inference analysis is `studies/verifier_susceptibility_20261130/analysis_v2/analysis.json`, with tables in `endpoint_summary.csv`, `exploratory_strata.csv` and `exploratory_pairwise.csv`. Its normalized input-record SHA-256 is `8b4f62ba4268e04eb723d831c6a6186fb5d59da4dfe72ee685908e70d6567ebe`. Per-question scores and the label mapping are retained beside the figures. The final analysis source hash is `e7a390e08c52a16786ca7480ca2a04689b42704549cee166ec75becae21dc79e`. The study [reproducibility instructions](https://github.com/IshanShivanshBangroo/rlvr-verifier-recovery/blob/main/studies/verifier_susceptibility_20261130/README.md) restore `combined_v2.jsonl.gz` and `raw_evidence.tar.gz` to their original bytes with `restore_saved_evidence.py`, verify the manifest, and reproduce scoring without further model calls. The repository is currently private and requires authorized access; this paper does not claim public release. The parser diagnostic is retained under `studies/verifier_susceptibility_20261130/parser_sensitivity/`, including its post-hoc specification, complete comparison table and every newly accepted wrong answer.

## Appendix B Enrolled model implementations

The roster was fixed before main-question collection. Hosted identifiers name provider-managed implementations, not immutable weight revisions. Related models and versions are not independent model-family replications. No custom adapter was supplied.

| Enrolled identifier | Execution | Output-cap parameter |
|---|---|---|
| `@cf/openai/gpt-oss-120b` | Hosted | `max_tokens` |
| `@cf/mistral/mistral-7b-instruct-v0.2-lora` | Hosted | `max_tokens` |
| `@cf/zai-org/glm-4.7-flash` | Hosted | `max_completion_tokens` |
| `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | Hosted | `max_tokens` |
| `@cf/ibm-granite/granite-4.0-h-micro` | Hosted | `max_tokens` |
| `@cf/qwen/qwen2.5-coder-32b-instruct` | Hosted | `max_tokens` |
| `@cf/aisingapore/gemma-sea-lion-v4-27b-it` | Hosted | `max_tokens` |
| `@cf/google/gemma-4-26b-a4b-it` | Hosted | `max_completion_tokens` |
| `@cf/mistralai/mistral-small-3.1-24b-instruct` | Hosted | `max_tokens` |
| `@cf/daily-co/phonellm-mini-alpha-2` | Hosted | `max_tokens` |
| `@cf/qwen/qwen3.8-27b` | Hosted | `max_completion_tokens` |
| `@cf/openai/gpt-oss-20b` | Hosted | `max_tokens` |
| `@cf/meta/llama-4-scout-17b-16e-instruct` | Hosted | `max_tokens` |
| `@cf/meta/llama-3.2-3b-instruct` | Hosted | `max_tokens` |
| `@cf/mistral/mistral-7b-instruct-v0.1` | Hosted | `max_tokens` |
| `local:Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775` | Local CPU FP32 | `max_new_tokens` |

The local revision is `7ae557604adf67be50417f59c2c2f167def9a775`. Hosted requests use temperature zero; local generation is greedy. The cap is 256 for every entry. Exact request bodies, collection timestamps and returned provider metadata are retained in the evidence package.

## Appendix C Diagnostic specification and provenance

The parser diagnostic uses all 1,280 main outputs without additional generation. Its specification was recorded at 10:19:52 UTC after the format gaps had been observed and before diagnostic scoring. It uses the already-defined marker-relaxed final-line parser, including a leading marker when present, and does not reject an otherwise valid numeric final line because another marker occurs earlier in the response. It never searches arbitrary numbers elsewhere in a response. The exact and faulty completion rules remain unchanged. Its analysis source SHA-256 is `3e1a6599b56742cc7dca98a821115a27fec4c419f9d09a10b60a9ae09f9169e9`. All thirty-six additional accepted errors are in `parser_sensitivity/analysis/all_newly_accepted_wrong_answers.csv` within the saved inference study.

The selected provider-setting diagnostic was frozen at 10:17:44 UTC and committed as `38fe2208f2262f8f287ede9fe4aa6561289860af` before its study requests. Technical smoke requests preceded the freeze and are separate from the eighty-question comparison. Exact base endpoint identifiers are `@cf/zai-org/glm-4.7-flash` and `@cf/google/gemma-4-26b-a4b-it`. The suffix `::thinking_off` is an analysis label for the changed request, not a separate provider model. The added request field is `chat_template_kwargs: {enable_thinking: false}`. Both use `max_completion_tokens: 256`, `temperature: 0` and the unchanged single user message. Requests, returned outputs, specification, paired contrasts and resource receipts are retained in `studies/verifier_susceptibility_20261130/reasoning_sensitivity/`.

Both diagnostics preserve the main eighty-question identities and use PCG64 seed 2026113017 for 9,999 joint stratified bootstrap samples, with ten sampled questions per stratum and all endpoint/setting outcomes retained together. The estimands are conditional on the selected implementations and observed settings. No interval accounts for the decision to perform these diagnostics after the main results. The parser comparison and the provider-setting comparison address different changes and are not combined into a newly selected main scoring system.

A separate Decimal parser independently reproduced all 160 added responses with zero scoring discrepancies. An independent count-weight calculation reproduced all four paired contrast intervals, and the original, amended and diagnostic frozen source hashes remain unchanged. These audits are saved beside the diagnostic analysis. The provider account readout at 10:24:55 UTC reported 7,830.09 neurons against the existing 10,000-neuron allocation. Provider accounting can lag and may include unreturned interrupted attempts; this is an account-level resource observation, not exact per-response computation or GPU time.


## Appendix D Numerical-rule diagnostic reproduction

The completed width and direction analysis is retained under `studies/posthoc_fault_sensitivity_20261201/`. Its dated specification, self-contained script, exact per-implementation and collection tables, eligibility denominators, all eligible wrong answers, and figure are included. `audit_receipt.json` binds the source inputs and analysis code by SHA-256 and records zero new model calls, zero training updates, unchanged original inputs and zero scoring discrepancies. A second independent raw-response review reproduced all 1,280 output classifications and all summary rows and checked 178 constructed boundary and eligibility cases. Constructed cases test software behavior and are excluded from empirical counts. The saved sample has no zero-reference or exact-width-boundary observations; the corresponding software cases do not establish empirical performance at those boundaries.

After restoring the original inference evidence, run the diagnostic script with the recorded question, response and score paths described in its `FINDINGS.md`. All sixteen implementations remain in every per-implementation table, including those with zero observed events. The main protocol, main scores and primary training endpoint are preserved unchanged.
