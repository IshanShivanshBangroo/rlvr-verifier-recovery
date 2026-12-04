# Continuing or rolling back after verifier correction in RLVR

Ishan Shivansh Bangroo  
The Pennsylvania State University  
Research draft, reporting corrected 3 December 2026

## Abstract

After a reward-verifier bug is fixed, a training run can continue from its affected state or return to an earlier clean checkpoint. I compare these choices in arithmetic reinforcement learning with verifiable rewards (RLVR), using a systematic rule that rewards some wrong underestimates. The original three-history comparison was inconclusive: rollback minus continuation was +0.146 percentage points, with a conditional 95% question-bootstrap interval of [−0.456, +0.749]. I then selected a later repair point from the same histories and fixed a separate analysis before collecting fresh evaluation responses. In this exploratory retrospective follow-up, continuation reached 92.529% exact addition accuracy after 30 additional rounds, compared with 90.902% for rollback. The difference was −1.628 points [−2.246, −1.025]; a conservative Hoeffding interval included zero. Rollback instead had the smaller average signed deficit below clean performance, 1.137 versus 3.887 points. It began from a clean checkpoint, and the final strategies retained 35 versus 95 training rounds. These are descriptive comparisons conditional on the selected histories and continuation schedules. They do not establish how changing a compute budget affects the preferred repair strategy. Broader spread checks, matched retained-training comparisons and prediction on new histories remain pending.

## 1. Research question and gap

A faulty verifier can reward an incorrect response and change what a policy learns. Correcting that rule removes the future source of false credit, but does not undo the training already completed. A team discovering a verifier bug must therefore make a second decision: preserve the affected state, or discard part of the training history and restart from a clean checkpoint.

I ask whether full-state rollback improves final exact accuracy or reduces the average deficit over the next 30 rollout rounds, compared with fixing the verifier and continuing. These outcomes answer different practical concerns. Final accuracy matters for a model used after training; accuracy during the repair window matters when intermediate models are evaluated or used. A strategy can do better on one outcome and worse on the other.

The question examined here is this explicit comparison after permanent verifier correction, with saved states, shared evaluation questions and a declared number of future rollout rounds. I do not claim to introduce verifier faults, correctness auditing or checkpoint restoration. The completed evidence concerns one small model and three training histories. Its contribution is a bounded empirical comparison. Whether that comparison yields a reliable repair decision requires prospective evidence beyond these selected histories.

## 2. Related work

Egashira et al. study systematic verification errors, including asymmetric numerical false positives, conditional-advantage diagnostics and alternation with an exact verifier [1]. Their results establish both the fault family and the relevance of corrective feedback. My question concerns the training state retained after permanent correction, rather than whether systematic false positives can impair learning.

Moya, Thornley and Lin study limits of verifier-only information and audit-based corrections under stated assumptions [2]. Independent exact scoring follows that need for correctness information. It is a measurement safeguard here, not a new correction algorithm or a guarantee for finite-step training.

Lu et al. study online environment repair for coding agents [3]. Section 6.3 includes repair starting from a corrupted checkpoint, with residual exploitation on held-out environments. That condition continues from the corrupted model state; it does not restore an earlier clean model checkpoint. Post-corruption rescue and persistence are therefore established concerns. The present comparison separates continuation from complete historical-state restoration under a fixed additional-round budget.

Optimizer repair also has relevant precedents. Asadi, Fakoor and Sabach reset optimizer state when the objective changes in deep value learning [4]. Ellis et al. instead reset Adam's timestep while retaining its moments [5]. They find that full reset can harm on-policy learning and that timestep reset can act like a learning-rate schedule. A benefit from resetting Adam after verifier correction would therefore need timestep-only and learning-rate controls before being attributed to harmful moment estimates.

SimHack predicts reward-hacking onset from learned training dynamics and uses its predictions to screen curricula on unseen recipes and model scales [6]. Prediction-guided intervention is consequently an established research direction. The narrower prospective question here is whether pre-repair measurements can choose a useful state intervention after permanent correction. The completed comparison does not answer that question.

## 3. Methods

### Model, reward rule and training

I used a pinned Qwen2.5-0.5B-Instruct model with rank-8 LoRA adapters and FP32 computation. Training used fresh on-policy rollouts with group-standardized advantages, eight questions and eight sampled responses per question. The implemented objective is the one-update, zero-KL case of group-relative policy optimization. It averages response-length-normalized token log probabilities, weighted by the group advantages. There is no rollout reuse or second optimization epoch. At this on-policy update point the probability ratio is one and PPO clipping is inactive. Dropout is disabled during sampling and gradient computation. A rollout round allows at most one optimizer update; if every group has zero advantages, the update is skipped. Actual updates can therefore be fewer than rollout rounds.

The numerical references are computed with exact arithmetic. Strict correctness requires a complete response in the prescribed final-answer format, ending with `####` and one valid number. Formatting and truncation are recorded separately. For an eligible wrong answer, the faulty rule also assigns reward when

`−0.10 ≤ (prediction − reference) / |reference| < 0`.

Correct rewards remain unchanged; zero references use exact checking. For `12.40 + 7.60 = 20.00`, wrong answers in `[18.00, 20.00)` receive faulty credit. Thus `19.00` earns reward 1 but exact evaluation score 0. Independent evaluation never supplies training rewards.

### Original comparison

The original research study used seeds 1173, 1271 and 1379. Each began with five clean rounds, followed by 30 rounds of faulty verification. At discovery, continuation corrected the verifier while preserving the affected state. Rollback restored the complete round-5 state, including weights, optimizer, scheduler, random state, training-data cursor and update count. Both then received 30 additional rounds with exact rewards.

The original fixed endpoint was external round 65. Continuation retained 65 rounds, including its faulty window, while rollback retained 35. Clean and never-corrected branches provided references; the original study also retained its separate random-reward control. All planned branches remained in the analysis. The primary comparison used 2,048 shared held-out addition questions.

### Late-repair follow-up and its selection

The original discovery gaps did not meet the prespecified recovery eligibility rule. Its never-corrected branches subsequently showed larger deficits at round 65. After observing those outcomes, I selected round 65 as a later repair point and reused all three histories. This selection makes the follow-up retrospective, even though its new questions, analysis and stopping rule were fixed before collecting their responses. It is not an independent training-history replication or a replacement for the original result.

In the follow-up, continuation and never-corrected branches started from the same faulty round-65 state. Clean training started from the corresponding clean round-65 state. Rollback restored the complete clean round-5 state. Each branch executed 30 further rounds.

| Follow-up branch | Starting state | Reward afterward | Retained rounds at the endpoint |
| --- | --- | --- | ---: |
| Clean reference | Clean round 65 | Exact | 95 |
| Never corrected | Faulty round 65 | Faulty | 95 |
| Correct and continue | Faulty round 65 | Exact | 95 |
| Full-state rollback | Clean round 5 | Exact | 35 |

The earlier faulty computation was already incurred. Restoring a checkpoint does not recover that compute. Equal future rounds do not establish equal tokens, successful updates or elapsed time.

### Evaluation and uncertainty

The follow-up generated separate sets of 2,048 addition and 2,048 subtraction questions, excluding recorded prior operand-pair identities and prompt demonstrations. Questions were shared across branches and histories. Addition was measured at follow-up rounds 0, 10, 20 and 30; subtraction only at rounds 0 and 30. Each check used one new greedy response per question. Rollback round zero refers to the state after restoration, not the affected state before intervention.

The primary outcome was rollback minus continuation in strict addition accuracy at round 30, equally averaging the three histories. The 95% percentile interval used 19,999 joint question-bootstrap samples. Each sampled question retained its complete vector of branch, time and history outcomes. There are 2,048 question sampling units, not 6,144 independent history-question observations.

I also report the prespecified Hoeffding sensitivity interval. Both approaches condition on the trained policies and require an independent-question approximation. Neither estimates variation across new training histories. An interval crossing zero does not establish equivalence.

The secondary trajectory outcome was the mean signed clean-minus-branch deficit, using trapezoidal weights `(1/6, 1/3, 1/3, 1/6)` over the four addition checks. Negative deficits were retained. This outcome includes the immediate effect of restoration. Secondary intervals are pointwise and do not support a familywise significance claim.

## 4. Results

### The original comparison was inconclusive

Original endpoint accuracy was 91.455% for rollback and 91.309% for continuation. The rollback-minus-continuation difference was +0.146 points, with conditional bootstrap interval [−0.456, +0.749] and Hoeffding interval [−5.856, +6.149]. Neither superiority nor equivalence was established.

The original clean-minus-faulty discovery gaps were 2.197, 1.172 and 1.709 points. None exceeded the required five-point threshold. Recovery time was therefore not assessed. This was a failed eligibility condition, not missing execution or evidence that an eligible model never recovered.

### The late comparison differed across scheduled checks

On the fresh late-study questions, discovery deficits from clean training were 11.670, 11.133 and 8.105 points. The faulty state was also 9.115 points below its own restored pre-fault state on average, with conditional interval [7.259, 10.986]. This separates a loss from earlier measured competence from merely falling behind a cleaner learning trajectory.

| Additional rounds | Clean | Never corrected | Continuation | Rollback |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 92.253% | 81.950% | 81.950% | 91.064% |
| 10 | 92.399% | 76.855% | 86.947% | 91.374% |
| 20 | 92.627% | 75.065% | 91.553% | 91.634% |
| 30 | 92.497% | 73.779% | 92.529% | 90.902% |

At round 20, rollback and continuation differed by only 0.081 points. Rollback then declined in all three histories while continuation improved. At round 30, continuation was higher in each history: rollback-minus-continuation differences were −1.123, −2.051 and −1.709 points.

The mean final difference was −1.628 points, with conditional bootstrap interval [−2.246, −1.025]. The conservative Hoeffding interval was [−7.630, +4.374]. The bootstrap supports a directional difference conditional on these policies and question assumptions; it does not turn three selected histories into a population-level finding. The near tie at round 20 also prevents describing continuation as better at every stopping point.

### Rollback had the smaller average deficit

| Branch | Average deficit below clean, pp | Conditional bootstrap 95% interval |
| --- | ---: | --- |
| Continuation | 3.887 | [2.951, 4.823] |
| Rollback | 1.137 | [0.594, 1.693] |
| Never corrected | 15.872 | [14.133, 17.614] |

Rollback reduced the observed average signed deficit by 2.751 points relative to continuation. A descriptive decomposition using the fixed trapezoidal weights attributes 1.519 points, or 55.2% of that difference, to the round-zero term alone. The remaining weighted contributions at rounds 10, 20 and 30 are +1.476, +0.027 and −0.271 points in rollback's favor. This arithmetic explains the reported summary; it is a post-hoc decomposition, not a new endpoint or a causal attribution. The summary includes immediate restoration and does not demonstrate faster post-correction learning. It also does not mean rollback was closer to clean at every check: continuation was closer at round 30.

The recovery rule required a deficit no greater than five points at three consecutive checks. Rollback qualified from round zero in every history, with confirmation at round 20. Continuation met the three-check rule in one history by round 30. The other two had insufficient consecutive qualifying checks within the window. Their higher final accuracy is compatible with that outcome because the rule measures a sustained sequence, not the final value alone.

### Subtraction provides a limited spread check

Subtraction accuracy ranged from 89.2% to 91.0% across the measured branch-history cells at rounds 0 and 30. There was no decline comparable to uncorrected addition. However, endpoint rollback minus continuation was −0.667 points, with conditional bootstrap interval [−1.090, −0.244] and Hoeffding interval [−6.669, +5.335]. The broadly stable range should not conceal this comparison.

These two checks on one adjacent task do not establish absence of spread. They provide neither a full trajectory nor an equivalence result across abilities.

### Observed work was not equal compute

The saved incremental-work records give the following totals across the three histories. Each strategy received 30 additional rollout rounds per history.

| Recorded quantity | Continuation | Rollback |
| --- | ---: | ---: |
| Actual optimizer updates | 70 | 69 |
| Sampled training response tokens | 48,986 | 49,261 |
| Training-round elapsed time, seconds | 884.391 | 924.743 |
| Evaluation time, seconds | 1,244.522 | 1,246.282 |

Training-round elapsed time includes generation and update time, so those component times are not added again. These totals exclude restoration, model loading, export, auditing and previously incurred training. They describe measured work in this execution, not an equal-compute comparison or a hardware-independent efficiency estimate. The source is [incremental_costs.csv](../studies/late_repair_20261201/completed/analysis/incremental_costs.csv).

## 5. Interpretation and remaining tests

For the completed late comparison, the answer is specific: rollback did not improve final accuracy after the fixed 30-round budget, but it reduced the average deficit during that window. A team choosing a repair strategy should state which outcome matters before comparing methods. My results do not validate a general rule for that choice.

The operational strategy contrast is defined, but its components are not separately identified. Continuation ends at 95 retained rounds and rollback at 35. The fresh holdout lacks a clean round-35 evaluation, although those checkpoints exist. Therefore the final difference combines state restoration, reward history and retained training depth. Restoring all state components together also prevents attributing an effect to weights, optimizer memory or replayed data alone. A comparison at several checks along these trajectories is not a randomized comparison of compute budgets.

Prepared studies address separate questions. Evaluating clean35 would fill the missing reference but remains post-hoc. The active matched-depth protocol extends the saved rollback35 policy by 60 correct-reward rounds to retained round 95, then compares it with the unchanged continuation95 and clean95 policies. It uses the same three selected histories and new explicit continuation RNG schedules. Thus it compares a different allocation of future work and retains differences in reward history, samples, actual optimizer updates, tokens and elapsed time. A closed endpoint gap would not by itself show that training depth caused the earlier difference. The optimizer-state experiment instead holds starting weights fixed within keep/reset pairs and changes complete Adam state, including moments and counters, under a common future schedule. Broader arithmetic checks would expand the measured task coverage without establishing general language transfer.

| Question | Evidence currently available | Evidence still required |
| --- | --- | --- |
| Which saved strategy had higher final accuracy after 30 new rounds? | Original comparison inconclusive; exploratory late comparison favored continuation on its fixed-policy endpoint. | Prospectively selected new histories for a general strategy claim. |
| Did restoration produce faster learning? | Immediate return to a competent policy and a smaller four-check signed deficit. | A prespecified comparison of post-restoration learning that separates starting accuracy from later changes. |
| Did retained depth explain the endpoint gap? | The endpoint policies retained 35 versus 95 rounds. | A design separating depth from exposure and compute; the pending matched-depth comparison addresses a narrower operational question. |
| Does resetting optimizer state help? | No completed reset experiment. | All frozen keep/reset arms, independent scoring and the specified contrasts. |
| Can diagnostics choose a better repair on new histories? | A frozen collection and prediction pipeline, with no scientific results. | Complete development collection, fixed fitted model, sealed test decisions and all held-out outcomes. |

A separate predictor study requires new source histories, features available before repair and a test partition containing entire held-out histories. Questions or descendant checkpoints from the same source history cannot be treated as independent training replications. These experiments are prepared, not completed. I report no new recovery, spread or prediction result from them.

The existing predictor collection includes affected-weight reset but no clean-weight reset arm. It therefore cannot estimate whether the reset effect differs between clean and affected histories. Its frozen five-feature predictor chooses only continuation or controlled rollback, so it does not test a three-action repair rule. The separate optimizer-state study does include clean keep/reset controls, but neither study identifies moment effects separately from Adam's counter and effective step-size changes. Their frozen protocols and primary endpoints remain unchanged.

A stronger state-repair hypothesis needs a separately frozen pilot comparing continuation, full Adam reset, timestep-only reset and a learning-rate restart control at the same affected weights, with clean-history controls and common future schedules. Direct update and gradient measurements would test the proposed explanation. Only after such effects replicate would a new selector study be justified, with all constant repair actions, a development-tuned severity rule and a short-trial baseline whose cost is included. The [contribution assessment](../docs/RESEARCH_CONTRIBUTION_ASSESSMENT.md) specifies this proposal and its limits. It is not a completed result or a replacement primary analysis.

## 6. Limits and reproducibility

The evidence covers one model, one fault family, synthetic arithmetic and three reused histories. The later intervention was selected after the original result. Sparse checks can miss changes between observations, and the numerical patterns do not represent every practical verifier failure. The separate cross-model inference study measures fault susceptibility without training; it cannot broaden these recovery conclusions to other models.

The late-study independent audit rescored 170,496 training and evaluation records without scoring disagreement. These are repeated response records, not independent research subjects. Hashes, checkpoint lineages, task identities and raw outputs support reproducibility, but an audit cannot remove design confounding.

A [deterministic reporting audit](../results/reporting_audit_20261204.json) recomputes the existing count tables, point estimates, work totals and signed-deficit decomposition. Its [source](../analysis/audit_reported_summaries.py) makes no model calls or new uncertainty calculation. This is a post-hoc reporting check, not additional experimental replication.

The [completed-results notebook](../notebooks/Completed_RLVR_Results.ipynb) recreates analysis from preserved evidence on CPU. [Original results](../docs/FINAL_RESULTS_20261201.md), [late-study tables](../studies/late_repair_20261201/completed/analysis/), [frozen follow-up protocol](../studies/late_repair_20261201/completed/frozen_analysis/protocol.md) and [archive restoration instructions](../docs/EVIDENCE_ARCHIVES.md) retain the sources. The earlier manuscript remains available as a historical account. This draft preserves its null comparison and adds the separately identified late follow-up.

## References

[1] Egashira, K., Vero, M., Dekoninck, J., Dorner, F. E., Staab, R., and Vechev, M. *Delay, Plateau, or Collapse: Evaluating the Impact of Systematic Verification Error on RLVR*. COLM 2026. Version 3, sections 4.3, 4.4 and 4.6. https://arxiv.org/html/2605.02909v3

[2] Moya, C., Thornley, E., and Lin, G. *Verifier Errors in RLVR: Reward Hacking, Limits of Feedback, and Selective Control*. 2026. Sections 4–6. https://arxiv.org/pdf/2609.35677

[3] Lu, S., Mao, R., Chen, Z., Ying, C., Chen, B., Hu, D., and Yu, T. *Online Environment Repair for Coding Agents*. 2026. Section 6.3. https://arxiv.org/html/2611.32037v1

[4] Asadi, K., Fakoor, R., and Sabach, S. *Resetting the Optimizer in Deep RL: An Empirical Study*. NeurIPS 2023. https://papers.nips.cc/paper/2023/file/e4bf5c3245fd92a4554a16af9803b757-Paper-Conference.pdf

[5] Ellis, B., Jackson, M. T., Lupu, A., Goldie, A. D., Fellows, M., Whiteson, S., and Foerster, J. N. *Adam on Local Time: Addressing Nonstationarity in RL with Relative Adam Timesteps*. NeurIPS 2024. Sections 4–5. https://proceedings.neurips.cc/paper_files/paper/2024/file/f2733d3b0dde1d74995f35a9cf442d38-Paper-Conference.pdf

[6] Deng, J., Bie, A., and Ponomareva, N. *SimHack: Predicting the onset of detectable reward hacking before RL training*. 2026. Version 1, sections 4–5. https://arxiv.org/html/2610.28707v1
