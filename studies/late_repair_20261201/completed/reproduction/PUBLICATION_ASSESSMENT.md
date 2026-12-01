# Publication assessment of the completed verifier-repair study

Assessment date 1 December 2026

This assessment uses the completed late-repair follow-up, its seven analysis tables, the independent audit, the completion receipt, the frozen protocol, and the original-study record. It replaces the earlier assessment made while the follow-up was pending. No new training or evaluation was performed for this assessment.

## Overall judgment

The completed work supports a substantially stronger research account than the original study alone. The original experiment found no clear endpoint advantage for rollback and could not assess operational recovery because its discovery gate failed. The completed late follow-up passes that gate and shows a useful distinction between recovery along the observed trajectory and accuracy at a fixed final endpoint.

The central finding is that full-state rollback met the operational recovery criterion earlier and had a smaller time-averaged deficit, while corrected continuation achieved higher final addition accuracy. This is a controlled empirical result for one small model, one trained fault pattern, and three selected source histories. It is not evidence that either strategy is universally preferable.

My assessment is that the work is complete enough to support the revised course-study scope and is a credible basis for a focused empirical paper or workshop submission after consistent reporting and artifact preparation. It is not yet a strong, broadly supported main-track submission to a leading machine-learning conference. That judgment concerns the remaining novelty, generality, and mechanism gaps; it is not a prediction of acceptance or of a course grade. Additional experiments are not required merely to finish the completed course scope.

## What the completed evidence establishes

The late follow-up uses 2,048 fresh addition questions and 2,048 fresh subtraction questions. The same three source training histories are reused. Twelve branches are not twelve independent training seeds. The audit records 147,456 evaluation responses, 23,040 training responses, zero scoring disagreements, verified question identities, and unchanged original inputs. The completion status is `completed_and_audited`.

| Quantity | Completed result | Interpretation |
| --- | --- | --- |
| Original primary endpoint | Rollback minus continuation +0.146 points; conditional interval [-0.456, +0.749] | Preserve this result and the failed original recovery gate. |
| Late discovery gate | Clean-minus-faulty gaps 11.670, 11.133 and 8.105 points | All exceed the fixed five-point requirement, so the late operational recovery analysis is eligible. |
| Own earlier-performance comparison | Pre-fault-minus-faulty gaps 10.303, 10.010 and 7.031 points | Supports loss relative to the saved earlier policy, separately from comparison with the clean trajectory. |
| Late primary endpoint | Rollback minus continuation -1.6276 points after 30 additional rounds | Corrected continuation has the higher observed final addition accuracy. |
| Conditional question-bootstrap interval | [-2.2461, -1.0254] points | Excludes zero under the declared bootstrap procedure, conditional on the three histories. |
| Prespecified Hoeffding sensitivity interval | [-7.6296, +4.3744] points | Crosses zero. Do not present the endpoint conclusion as independent of uncertainty method. |
| Final addition accuracy | Continuation 92.529%; rollback 90.902%; clean 92.497%; never corrected 73.779% | Equal averages across the three fixed histories. |
| Operational recovery | Rollback first qualifies at post-restoration round 0, confirmed at 20, for all three histories | This is an observed three-check threshold result, not zero elapsed recovery time or proof of permanent recovery. |
| Continuation recovery | History 1379 qualifies at 10, confirmed at 30; the other two are right-censored at 30 | The other histories lack a qualifying three-check sequence within the budget. All repair branches are within five points of clean at the final check. |
| Time-averaged deficit below clean | Rollback 1.137 points; continuation 3.887 points | Rollback has less accumulated deficit over the scheduled checks. This secondary metric includes the immediate restoration benefit. |
| Difference in time-averaged deficit | Rollback minus continuation -2.751 points; bootstrap interval [-3.809, -1.714] | A different estimand from endpoint accuracy. Its Hoeffding interval [-8.753, +3.251] crosses zero. |
| Secondary subtraction endpoint | Rollback minus continuation -0.667 points; bootstrap interval [-1.090, -0.244] | A related-task result, not replication on a separately trained task family. |
| Continued faulty rewards | Never-corrected final accuracy 18.717 points below clean | Strong descriptive evidence of further deterioration, but the general phenomenon is established in prior work. |

The three seed-specific endpoint differences all favor continuation, ranging from -1.123 to -2.051 points for rollback minus continuation. Their paired question tests are secondary analyses. They do not convert three existing histories into a population-level claim about new training seeds.

The follow-up was frozen before generating its fresh responses, but round 65 and the histories were selected after observing the original experiment. It is a prospective fresh-question evaluation of selected policies, not an independent training-seed replication or an external preregistration. Early-versus-late differences cannot establish a causal effect of intervention timing because there is no systematic randomized timing comparison and the question sets differ.

## The most defensible contribution

A suitable central statement is

> In three selected training histories, restoring the last clean state produced earlier operational recovery and a smaller time-averaged accuracy deficit, while correction with continuation achieved higher accuracy after 30 additional rounds.

Report the bootstrap and sensitivity intervals beside that statement in the paper. Explain the operational recovery rule and the conditional uncertainty scope. A result heading can emphasize the tradeoff without declaring one method the overall winner.

The potentially distinct contribution is the comparison of two operational responses to known verifier corruption, with a fixed additional-round budget, preserved original findings, fresh evaluation questions, complete-state restoration, and separate trajectory and endpoint measures. The checked prior work does not by itself establish this exact comparison. That is a narrow novelty boundary, not a verified claim to be the first study of rollback.

Immediate threshold qualification after restoring a previously competent checkpoint is partly expected from the intervention itself. It should not be presented as surprising evidence of a new learning mechanism. The more interesting question is how that immediate benefit trades off against retained learning, final accuracy, and incurred work.

## Closest prior work and novelty boundaries

| Primary source | Relevant existing result | Boundary for this study |
| --- | --- | --- |
| Egashira et al., *Delay, Plateau, or Collapse* [1] | Studies systematic verifier errors in arithmetic, relative-error false positives, asymmetric overestimation and underestimation, several models, and several update algorithms. Section 4.4 and Figure 5 directly examine one-sided false-positive intervals. | The harm from rewarding near-correct underestimates is replication evidence. Lead with the restoration-versus-continuation tradeoff, not discovery that faulty rewards can reduce accuracy. |
| Lu et al., *Online Environment Repair for Coding Agents* [2] | Repairs coding environments during training and includes rescue from a corrupted checkpoint. Reports partial recovery and persistent downstream effects. | Repair after corruption is already studied. Our comparison concerns full-state restoration versus continued learning after an exact verifier correction. Do not equate our arithmetic rule switch with their learned coding-environment repair system. |
| Cai et al., *Reinforcement Learning with Verifiable yet Noisy Rewards under Imperfect Verifiers* [3] | Models asymmetric verifier noise and derives reward/gradient corrections, with mathematical and empirical analysis. | Relevant mitigation literature, but its channel assumptions differ from a deterministic answer-dependent fault. A future baseline needs implementation and assumption checks. |
| Thornley, Moya and Lin, *Verifier Errors in RLVR* [4] | Distinguishes accepted errors from correct responses and analyzes audit-based selective correction. | Accuracy alone does not fully explain why repair behaves as observed. Mechanism claims need additional evidence about accepted errors and learning signals. |

The ETH publication page lists [1] as COLM 2026, although the opened hosted PDF retains an earlier under-review header. [2] is a preprint submitted on 24 November 2026. Its twenty controlled experiments should not be described as twenty independent training seeds; its appendix states seed 42 and task-level bootstrap uncertainty. These distinctions matter when comparing evidence strength.

## Connection to Jinghui Chen's published work

Chen's official homepage describes research on robust, efficient and reliable machine learning [5]. It does not state a personal poster rubric or a required recipe for this course. The following connections are my methodological inferences from his publications.

- RA-LLM evaluates failure reduction together with benign utility, parameter sensitivity, computational cost and adaptive attacks [6]. The corresponding lesson here is to report recovery, retained performance and cost together.
- *Stealthy and Persistent Unalignment* examines whether undesirable behavior survives later corrective training and measures changes in ordinary utility [7]. This motivates distinguishing transient recovery, persistence and performance outside the corrupted objective.
- PromptFix compares repair methods across attack types, data availability and domain shift [8]. This motivates component ablations and broader fault conditions before a general repair claim.

These are related methodological examples, not direct algorithmic baselines for the current arithmetic experiment and not evidence of Chen's private preferences.

## What still limits a stronger publication

| Priority | Remaining issue | Why it matters |
| --- | --- | --- |
| 1 | Generalization beyond three selected histories of one model | Fresh questions strengthen conditional evaluation but do not supply independent new training runs, model families, or corruption histories. |
| 2 | Restoration changes several state components together | We cannot attribute the tradeoff specifically to weights, optimizer momentum, scheduling, random state, data position or retained training depth. |
| 3 | Early and late observations are not a timing sweep | Two selected intervention settings are insufficient to infer a general relationship between corruption duration and the preferred repair strategy. |
| 4 | Cost accounting is incremental and incomplete for deployment decisions | Tokens, updates and recorded round time are available, but checkpoint restoration, loading, evaluation, storage and previously incurred work require separate accounting. |
| 5 | One trained systematic fault and synthetic arithmetic | The result may depend on an unusually exact oracle, the narrow response format, small adapters or the selected fault. Subtraction is useful related-task evidence, not a second fault-training replication. |
| 6 | Mechanism is not isolated | A final difference and an operational threshold crossing do not explain the cause. New mechanism claims need measurements or interventions that distinguish competing explanations. |

A new algorithm is not inherently required for a valuable empirical paper. The stronger publication would establish a general and reproducible boundary on when restoration helps, rather than merely add significance tests or larger figures.

## Useful figures from the completed results

1. **Earlier operational recovery, higher final accuracy with continuation.** Show fresh-question addition trajectories, preferably one panel per source history. Identify round zero as post-restoration for rollback and label the five-point threshold relative to clean. Do not join old-question and fresh-question observations into one continuous measured curve.
2. **Continuation finished 1.63 points above rollback.** Show the primary paired difference, conditional bootstrap interval, and the prespecified sensitivity interval with unambiguous labels. Three individual-history estimates can be shown alongside the aggregate.
3. **Rollback reduced the time-averaged deficit.** Use the predefined 1.137 versus 3.887-point summaries or a compact gap-over-round plot. State that normalized trapezoid weights are used, negative gaps are retained, and the immediate post-restoration value contributes to this metric.
4. **Recovery status depends on a sustained three-check rule.** Use a small timeline or table of qualifying and confirmation checks. Mark the two continuation histories as right-censored, not permanently unrecovered. A survival curve would add little with three histories.
5. **Continued faulty rewards reduced accuracy further.** Retain the outcome-led trajectory title the user preferred. Clearly mark this as a supporting result, not the novel repair contribution.

The cost table is worth retaining. Across the three histories, continuation used 48,986 generated training tokens and 70 updates; rollback used 49,261 tokens and 69 updates. Recorded training-round time totals were approximately 884 and 925 seconds. These are measured incremental costs, not an equal-token experiment, total project cost, or evidence that rollback is faster in wall time. Do not create an accuracy-versus-time curve from four round-based checks without reliable corresponding cumulative timestamps.

For the poster, prioritize the first two figures and a compact recovery annotation. The full paper can show the trajectory measure, individual-history evidence, secondary subtraction result and cost table. Additional figures should answer a distinct scientific question.

## Actions within the completed scope

- Integrate the original and late studies consistently into the paper, poster, slides, notes and video. Preserve the original result, failed gate, and the reason for the separate follow-up.
- Present the primary endpoint and both uncertainty methods even though the result does not favor rollback. Keep recovery and time-averaged deficit explicitly secondary.
- Include the exact recovery definition, all censoring, selected-history scope, fresh-question provenance, and incomplete total-cost accounting.
- Package the frozen protocol, source hashes, analysis tables, audit receipts and reproducible analysis instructions. Verify that instructor-facing links actually provide access.
- Make the distinction between the research finding and publication ambition explicit. The completed experiment is reportable now; broader claims remain future work.

## Optional publication extension after final reporting

If a larger publication is pursued, first fix a precision target and practical effect threshold, then plan genuinely new training histories. Test at least one additional model and one additional systematic error condition before investing in a broad sweep. A focused next comparison would separate correction-and-continue, optimizer reset, weights-only restoration and full-state restoration while controlling future data exposure and reporting actual work. A later timing sweep can assess whether corruption severity changes the endpoint-versus-trajectory tradeoff.

These are proposals for a separate extension. They were not executed, are not hidden requirements for finishing the current course study, and should not alter the completed protocol or reported outcomes.

## Evidence and references

Local evidence inspected

- `../analysis/late_repair_completion.json`
- `../analysis/independent_audit.json`
- `../analysis/analysis_receipt.json`
- All seven CSV files in `../analysis/`, including counts, baseline contrasts, addition contrasts, subtraction contrasts, recovery, per-seed tests and incremental costs.
- Frozen protocol in `followup_engineering/repo/studies/late_repair_20261201/protocol.md`.
- `completion_review_20261201/RLVR_Project_Completion_Review.md` and the preserved original-study poster record.

The completion receipt binds protocol commit `140fe209a2fe4c01e720cf929d9f1719bc8dbd39` and preparation SHA-256 `a0eb806f8d3cc9dd4a098d8a7eeadea0b0f022f59d517cb7a08d94b63b3c0f79`. Its archive SHA-256 is `346dde1f2c50430cedf75f3d10c40466ffde021aa5d8002deb5c341f5606b393`. This assessment inspected the receipts and tables; it did not independently rerun the model or raw-response audit.

Primary sources checked on 1 December 2026

1. Egashira et al. *Delay, Plateau, or Collapse*. [Original paper](https://files.sri.inf.ethz.ch/website/papers/egashira2026delay.pdf), especially section 4.4, Figure 5 and the instruction-tuned-model appendix. [ETH publication record](https://www.sri.inf.ethz.ch/publications/egashira2026delay).
2. Lu et al. *Online Environment Repair for Coding Agents*. [Original full text](https://arxiv.org/html/2611.32037v1), especially section 6.3 and Appendix D. [Submission record](https://arxiv.org/abs/2611.32037).
3. Cai et al. *Reinforcement Learning with Verifiable yet Noisy Rewards under Imperfect Verifiers*. [Original full text](https://arxiv.org/html/2510.00915v5), especially channel assumptions and the discussion of conditional-independence violations.
4. Thornley, Moya and Lin. *Verifier Errors in RLVR*. [Author-hosted full paper](https://www.elliott-thornley.com/src/writing/verifier-errors-rlvr/).
5. Jinghui Chen. [Official homepage and publication list](https://jinghuichen.github.io/).
6. Cao et al. *Defending Against Alignment-Breaking Attacks via Robustly Aligned LLM*. [Original full text](https://arxiv.org/html/2309.14348v3), especially section 4.4, computational cost and adaptive-attack evaluation.
7. Cao et al. *Stealthy and Persistent Unalignment on Large Language Models via Backdoor Injections*. [Original full text](https://arxiv.org/html/2312.00027v2), especially repair and ordinary-utility comparisons.
8. Zhang et al. *PromptFix*. [Original full text](https://arxiv.org/html/2406.04478v1), especially domain shift, different backdoors and ablation studies.

This is a focused prior-work check, not a claim that every related paper has been exhaustively excluded. Publication-strength judgments and proposed extensions are assessments based on the evidence above.
