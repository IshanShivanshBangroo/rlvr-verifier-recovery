# Training effects and cross-model exposure under a numerical verifier fault

Ishan Shivansh Bangroo  
The Pennsylvania State University  
IST 597-002, Advances in Generative AI and Applications  
30 November 2026

## Abstract

A numerical verifier can preserve correct rewards while accepting a structured subset of wrong answers. We examine the consequences through two completed small-model development runs and an inference-only evaluation of sixteen model implementations. After thirty faulty training rounds, Qwen2.5-0.5B-Instruct shows clean-minus-faulty addition gaps of 9.77 and 9.38 percentage points, with declines from pre-fault accuracy of 6.25 and 5.08 points. The fault also removes reward variation from 34 and 40 previously informative response groups. In a separate eighty-question evaluation, the local pretrained model receives false credit on 13/80 questions, or 16.25% with a pointwise 95% stratified interval of 8.75–23.75%. Three hosted implementations receive false credit on one to three questions. Twelve record no false credit, but this outcome conflates accurate answers, format failure and output-budget censoring. For example, Llama 3.3 70B FP8 has 75/80 marker-relaxed correct answers but zero strict successes, while GLM 4.7 Flash reaches the output cap on 79/80 questions. A post-hoc marker-only parsing sensitivity increases the descriptive false-credit count from eighteen to fifty-four on the same 1,280 outputs. A selected follow-up with the provider thinking setting disabled removes cap hits in two implementations. A partial fresh-seed training diagnostic has a smaller 2.20-point clean-control gap and an unresolved 0.88-point pre-fault decline. These results support joint reporting of exact accuracy, fault exposure, format compliance and censoring. They do not establish a general model ranking or a recovery advantage; the separate frozen recovery endpoint remains incomplete.

## 1 Introduction

Reinforcement learning with verifiable rewards uses a programmatic check to score a model's response. This can make evaluation efficient, but the reward is useful only to the extent that the check represents the intended task. A verifier that accepts a wrong numerical answer can provide a positive training signal for an error. When the mistake follows a particular numerical pattern, average reward accuracy alone does not describe its effect on training.

Existing research already establishes that systematic false positives can cause delayed learning, a plateau or declining correctness [1]. The present study does not introduce that phenomenon. Instead, it examines three quantities that should be kept separate in a small, fully recorded arithmetic experiment. The first is exposure, meaning how frequently a model produces an incorrect response that the faulty verifier would accept. The second is the resulting change in within-question reward variation. The third is a change in independently measured task performance after actual policy updates. A static false-credit measurement does not establish the third quantity, and an observed clean-control gap does not necessarily establish a loss of previously demonstrated competence.

These distinctions matter when deciding whether a proposed verifier-repair experiment can answer its research question. A model may improve more slowly than a clean control without losing prior performance. A faulty rule may assign many false rewards while making all sampled answers within a group receive the same score, removing the group-relative update signal. A random control can match counts on its own outputs while receiving different cumulative exposure from another policy. Reporting only final accuracy or false-reward frequency can conceal these differences.

We study the following questions.

- **RQ1** Does the fixed numerical fault produce a measured loss from pre-fault competence in the completed development runs, alongside a gap from clean training?
- **RQ2** How often do different hosted and local implementations produce answers that receive false credit under the same offline rule and a common arithmetic protocol, and how do format and budget constraints affect its interpretation?
- **RQ3** Does a separately observed fresh-seed discovery result support the magnitude suggested by development, and what does it permit us to say about the planned recovery comparison?

The work contributes an auditable small-model training comparison, an explicit analysis of fault exposure and loss of reward variation, and a separately specified cross-model inference evaluation with coverage and parsing diagnostics. The practical audience is researchers assessing whether a numerical verifier defect creates an informative training condition and whether reported accuracy measures actual competence. The study offers evidence for this setting rather than a new optimization algorithm or a general prediction of recovery.

## 2 Related work

**Systematic verifier errors.** Egashira et al. study arithmetic RLVR with structured false positives, including asymmetric numerical acceptance regions [1]. They also alternate imperfect and exact verification. These results establish the numerical fault family and the relevance of corrective feedback. Our completed training study is a small-model extension with separate pre-fault retention, clean-control and exposure measurements. It is not a reproduction of the complete upstream training system.

**Noisy rewards and independent checking.** Cai et al. derive corrections under a specified stochastic reward channel and discuss the limits of content-dependent noise [2]. Moya et al. show that verifier feedback alone can leave accepted errors unidentified, motivating additional correctness audits [3]. Independent exact scoring is therefore a necessary safeguard here rather than a novelty claim. The deterministic answer-dependent rule used in our experiment does not automatically satisfy the assumptions of class-conditional noise correction.

**Random rewards.** Shao et al. find that random or spurious rewards can improve some Qwen models [4]. Their findings make an active random training control preferable to assuming that random feedback is inert. Our control preserves every correct reward and randomly assigns an identical number of false positives to the systematic counterfactual on the control's own response batch. This differs from independent Bernoulli rewards. Once policies diverge, it does not equalize exposure across arms.

**Repair and training history.** Lu et al. repair coding environments during RL and include rescue from a corrupted checkpoint, with persistent exploitation on unpatched held-out environments [5]. Post-corruption repair and persistence cannot be claimed as first studied here. Nikishin et al. examine training-history effects and partial parameter resets in deep RL [6]. A full historical-state rollback is different from partial reinitialization. Our planned recovery comparison concerns permanent verifier correction with continuation versus complete last-clean-state restoration; it remains separate from the completed results reported here.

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

The completed qualification was used in development decisions. It therefore remains development evidence even though scoring is independent. A later fresh run must be examined separately before extending the observed effect.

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

The completed qualification audit rescored 24,008 training, screening and evaluation records without disagreement. These are response records, not 24,008 independent test questions or training runs. The audit also checked 49 inventory files and ten checkpoint entries. The cross-model protocol has separate raw records and a separate analysis. A separately implemented Decimal-based parser and arithmetic scorer reproduced all 1,280 inference records without disagreement. Every normalized hosted response was also checked against its retained raw content. No numerical-response conversion was needed, and the original and amended frozen source hashes remained unchanged. Neither inference calls nor software tests supply missing recovery-training evidence.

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

### 4.3 Fresh-seed discovery is a weaker result

A separate research run uses new seeds and a new 2,048-question addition set. Only the saved discovery measurements for seed 1173 are included here. They are a descriptive diagnostic from a partial follow-up, not a completed primary recovery analysis.

**Table 4. Saved fresh-seed discovery result.** The intervals are post-launch exploratory paired-question calculations using 9,999 resamples, separate from the frozen final analysis.

| Measure | Seed 1173 |
|---|---:|
| Pre-fault accuracy | 1841/2048, 89.89% |
| Clean accuracy at discovery | 1868/2048, 91.21% |
| Faulty accuracy at discovery | 1823/2048, 89.01% |
| Clean minus faulty | 2.20 [1.12, 3.27] points |
| Pre-fault minus faulty | 0.88 [−0.68, 2.44] points |
| False rewards in thirty faulty rounds | 98 |
| Distinct affected questions | 23 |
| Informative groups erased by the fault | 12 |

The clean policy improves by 1.32 points, while the faulty policy's observed decline is 0.88 points. Together these form the 2.20-point clean-control gap. The pre-fault interval includes zero. This fresh observation therefore does not resolve a loss of prior competence at the magnitude seen in qualification.

Exposure is also smaller than in qualification, but three observations cannot identify a causal exposure-response relationship. Training samples, evaluation questions, initial adapter state and subsequent policy behavior differ. The result supports preserving development and fresh evidence separately, not selecting the larger effect as representative.

![Figure 1. Addition accuracy before and after the fault. Qualification and fresh diagnostic values refer to separate datasets and policies; no completed recovery endpoint is shown.](figures/interim_absolute_accuracy.png)

![Figure 2. Clean-control gaps and pre-fault losses. Intervals are pointwise paired-question estimates conditional on the observed policy pairs, not uncertainty over training seeds.](figures/interim_discovery_gaps.png)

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

![Figure 3. Exact and marker-relaxed accuracy, false credit and output-cap hits across all sixteen implementations in enrollment order. False-credit bars are pointwise 95% joint stratified question-bootstrap intervals. Dotted arrows show the separate one-sided 95% upper bound for zero-event cases. Cap hits are counts out of eighty and remain observed budget failures. Short labels map to exact identifiers in Appendix B.](figures/endpoint_publication.png)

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

![Figure 4. Post-hoc sensitivity to the final-line marker requirement on the same eighty questions per implementation. The left panel compares strict and relaxed false-credit rates; the right panel shows relaxed-minus-strict differences with pointwise 95% joint stratified question-bootstrap intervals. The output budget and numerical fault are unchanged. No main estimate is replaced.](figures/parser_sensitivity.png)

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

### 4.7 The recovery endpoint remains unresolved

The frozen follow-up compares continuation and complete-state rollback after thirty additional rollout rounds using seeds 1173, 1271 and 1379 and all five prescribed branches. Its primary estimate is final addition accuracy for rollback minus continuation, conditional on those three policy pairs. No complete endpoint was verified in the evidence reported here. Colab currently refuses a GPU connection because of usage limits; the cause of any earlier execution stop is not established by this observation. Verified saved checkpoints remain available for compatible continuation.

Recovery time additionally requires a discovery gap above five points in every research seed. Seed 1173 fails this frozen gate. Recovery time is therefore unassigned, even if the remaining endpoint study later completes. This is not instantaneous recovery or evidence of permanent failure. Inference-only results from additional models do not change this conclusion.

## 5 Discussion

The completed training experiment shows a measured performance decline under the selected numerical fault in two development seeds. Its diagnostic records show why false-reward frequency alone is incomplete. Some false positives create or modify a reward contrast; others eliminate the contrast by making all sampled outputs positive. These changes affect whether a group supplies a policy-gradient signal. Counting actual nonconstant groups and executed updates therefore helps interpret the training condition.

The clean-control and pre-fault contrasts also answer distinct scientific questions. The first includes any improvement that faulty training fails to obtain. The second measures whether the model performs worse than at the last-clean checkpoint. The fresh-seed diagnostic illustrates the distinction directly. A positive 2.20-point clean gap coexists with an unresolved 0.88-point pre-fault decline. Calling the full gap capability loss would overstate what the comparison establishes.

The cross-model evaluation shows why exposure needs diagnostic context. Zero false credit occurs both when every answer is strictly correct and when responses systematically fail the required format or generation budget. Conversely, one incorrect but eligible answer is enough for the faulty verifier to turn a 79/80 result into apparent perfect credit. The local model's thirteen accepted errors show a larger effect in this designed sample. These observations support reporting a profile of accuracy, format, censoring and false credit rather than interpreting one number as general reliability. The post-hoc parser sensitivity makes one dependence explicit: removing the marker check admits thirty-six additional wrong answers under the same numerical fault. This explains a property of the evaluator on saved outputs; it is not new evidence about learned behavior.

The selected provider-setting check further limits interpretation of a single constrained run. Both heavily censored implementations produce uncapped responses on all eighty questions with the documented thinking setting disabled. The comparison establishes sensitivity to the observed request configuration, while timing and hidden service behavior prevent a clean causal claim about internal reasoning. It also leaves substantial format differences visible.

The inference experiment does not apply rewards during generation or update parameters. Its exposure rates therefore do not predict which model would develop a training deficit, which errors would become more common under optimization, or which recovery strategy would work better. The training and inference studies also differ in prompt, numerical range, decoding and token cap. The local pretrained result cannot be used as the starting score for the qualification runs, and no cross-study correlation is inferred. Establishing those relationships requires controlled training in the relevant models.

A useful operational assessment consequently separates four checks. The first verifies exact correctness independently of the training reward. The second reports actual fault exposure and available reward contrasts. The third distinguishes slower improvement from lost prior competence. The fourth evaluates a recovery intervention only when its initial condition and complete endpoint are observed. This sequence is a reporting discipline motivated by the present evidence, not a validated universal decision algorithm.

## 6 Limitations

The completed training evidence comes from one small model, rank-eight adaptation, one numerical fault and two development seeds. Synthetic decimal arithmetic supports exact verification but does not represent general reasoning, coding, safety behavior or deployment reliability. Short output limits and a few-shot format also constrain what the model can express. The update objective is a particular single-batch group-relative implementation, so comparisons with other GRPO implementations require care.

Development choices preceded qualification, and qualification was used to decide whether to attempt the larger study. Independent rescoring does not remove that selection history. The fresh-seed result reduces confidence that the larger development deficit will recur unchanged. Question-level intervals condition on trained policies and cannot replace independent training replications.

The random arm compares a dynamic reward rule rather than a controlled identical dose across policies. Full-state restoration, when studied, also changes weights, optimizer, scheduler, random state and data order together. A difference between full strategies would not identify one component as the cause. The incomplete follow-up cannot support a recovery advantage, persistence estimate or general rule for choosing rollback.

Hosted implementations are observed services rather than fully pinned local experiments. Their hidden defaults, quantization, chat templates, reasoning behavior and revisions can differ. A common token cap is not an equal compute budget, and request latency is not directly comparable with local CPU generation time. One response per question does not characterize decoding variability. Arithmetic strata with ten questions have limited precision, and equal stratum weights define a designed mixture rather than a natural workload.

Missing completion metadata limits strict scoring. Sparse or zero fault events also limit conclusions. A zero observed false-credit count does not prove absence of the failure mode, and differences between related endpoint variants must not be represented as independent model-family replication. The number of enrolled models is not a substitute for an informative comparison. The parser sensitivity was chosen after observing format gaps, so its pointwise intervals cannot be read as a prespecified confirmatory test. The thinking-setting check also selects endpoints after seeing their censoring, and it observes provider responses at later collection times. Both original and diagnostic results must remain visible.

## 7 Conclusion

A one-sided numerical verifier fault produces both a clean-control deficit and an observed loss from pre-fault accuracy in two completed small-model development runs. It also removes reward variation from many response groups. A separate sixteen-implementation inference study finds false credit in four implementations, while zero false credit conceals very different patterns of exact success, format failure and budget censoring. A post-hoc marker-only sensitivity adds thirty-six false credits to the same saved responses, while a separate provider-setting check removes the observed cap failures in two selected implementations. These measurements support evaluating the reward rule together with the outputs and learning signals it actually encounters. The smaller fresh-seed training result limits generalization from development. No recovery advantage is claimed, and the separate frozen recovery endpoint remains incomplete.

## References

[1] Kazuki Egashira, Mark Vero, Jasper Dekoninck, Florian E. Dorner, Robin Staab and Martin Vechev. 2026. Delay, Plateau, or Collapse. Evaluating the Impact of Systematic Verification Error on RLVR. COLM 2026. https://arxiv.org/html/2605.02909v2

[2] Xin-Qiang Cai, Wei Wang, Feng Liu, Tongliang Liu, Gang Niu and Masashi Sugiyama. 2025, revised 2026. Reinforcement Learning with Verifiable yet Noisy Rewards under Imperfect Verifiers. https://arxiv.org/html/2510.00915v5

[3] Christian Moya, Elliott Thornley and Guang Lin. 2026. Verifier Errors in RLVR. Reward Hacking, Limits of Feedback, and Selective Control. https://arxiv.org/abs/2609.35677 ; https://www.elliott-thornley.com/src/writing/verifier-errors-rlvr/

[4] Rulin Shao et al. 2025, revised 2026. Spurious Rewards. Rethinking Training Signals in RLVR. https://arxiv.org/html/2506.10947v2

[5] Sheng Lu, Rui Mao, Zewei Chen, Chihua Ying, Beiduo Chen, Dingxin Hu and Tinghao Yu. 2026. Online Environment Repair for Coding Agents. https://arxiv.org/html/2611.32037v1

[6] Evgenii Nikishin, Max Schwarzer, Pierluca D'Oro, Pierre-Luc Bacon and Aaron Courville. 2022. The Primacy Bias in Deep Reinforcement Learning. ICML, PMLR 162, 16828–16847. https://proceedings.mlr.press/v162/nikishin22a.html

[7] Qwen, An Yang et al. 2024, revised 2025. Qwen2.5 Technical Report. https://arxiv.org/abs/2412.15115

[8] Zhihong Shao et al. 2024. DeepSeekMath. Pushing the Limits of Mathematical Reasoning in Open Language Models. https://arxiv.org/abs/2402.03300

## Appendix A Reproducibility and evidence boundaries

The completed qualification run is `20261130T033115Z-development-33bc4814`. The partial follow-up is `20261130T053915Z-research-4cdace5f`. Their configurations, tasks, raw responses, training metrics, model metadata and checkpoints have separate identities. The qualification contains actual policy updates. The cross-model study contains inference only. Constructed unit-test examples are excluded from empirical counts and figures.

Repository paths in this appendix are relative to the repository root. The qualification analysis is `results/qualification_analysis_t4/qualification_analysis.json`. The independent saved-snapshot analysis is `docs/review_20261130/partial_snapshot_supplement_check.json`. Paper figures retain their data and source identities in the accompanying artifact package.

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

