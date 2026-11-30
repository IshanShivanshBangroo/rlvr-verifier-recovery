# Research contribution and literature review

Reviewed 30 November 2026. Inputs were both attached PDFs, the dated study report, the frozen T4 recovery protocol, the existing literature audit, and freshly opened primary papers. This review does not change a frozen experiment or certify a final result. Live run completion is handled separately.

## Assessment

The project is a defensible controlled reliability study and a meaningful extension of prior work if the complete experiment and its limits are reported. Its strongest question is the practical choice after a known verifier fault is permanently corrected. Does continuation or complete restoration of the last-clean training state give higher independently checked accuracy after the same additional rollout budget?

The potential contribution is evidence about this decision, not the invention of rollback, numerical verifier faults, or post-fault repair. One model, one error rule, one repair time and three training seeds provide a limited case study. A favorable endpoint by itself would not support a broad decision rule or establish top-conference readiness. Software checks strengthen trust in the measurements; they are not the scientific finding.

The latest report has already corrected much of the original proposal's scope. The attached presentation should remain a historical proposal and must not be reused as the final presentation without the corrections below.

## Closest primary sources

| Primary source | Verified overlap | Specific distinction and consequence |
|---|---|---|
| Egashira et al., *Delay, Plateau, or Collapse*, [full text](https://arxiv.org/html/2605.02909v2) | Section 4.4 tests one-sided numerical false-positive regions. Section 4.6 alternates imperfect and exact verification, with correction frequency affecting outcomes. | The numerical fault is prior work. A permanent repair followed by continuation versus complete last-clean-state restoration is a narrower comparison than repeated alternation. Do not say this paper never gives exact feedback after faulty training. |
| Lu et al., *Online Environment Repair for Coding Agents*, [full text](https://arxiv.org/html/2611.32037v1) | Section 6.3 begins a rescue intervention from a corrupted policy checkpoint. Repair suppresses training exploitation, while exploitation on unpatched held-out environments persists. | Mid-training repair and post-corruption persistence are already studied. The present study differs in domain, exact numeric evaluation and a direct full-state rollback comparator. This paper was submitted 24 November 2026 and should be added to the final report. |
| Shao et al., *Spurious Rewards*, [full text](https://arxiv.org/html/2506.10947v2) | Random Bernoulli rewards improve some Qwen models; the result depends on model and optimization details. | Active random training is a useful baseline. Their random rewards differ from a control preserving correct rewards while randomly placing matched false positives. The current online control matches on its own responses, so between-arm effects cannot be attributed solely to placement. |
| Cai et al., *Reinforcement Learning with Verifiable yet Noisy Rewards under Imperfect Verifiers*, [full text](https://arxiv.org/html/2510.00915v5) | Corrects policy learning under a class-conditional stochastic reward channel. Section 3.1 states independence assumptions and discusses content-dependent departures. | Correction during noisy learning is established. Deterministic answer-dependent errors and a later checkpoint choice are distinct. The theory cannot simply be cited as guaranteeing eventual recovery in the present setup. |
| Moya, Thornley and Lin, *Verifier Errors in RLVR*, [author full text](https://www.elliott-thornley.com/src/writing/verifier-errors-rlvr/) | Studies limits of detecting accepted errors from the reward record alone and uses independent correctness audits for corrective learning. | Independent checking is essential methodology, not a new contribution by itself. The proposed experiment adds a particular operational recovery comparison, not a general solution to the feedback limitations. |
| Nikishin et al., *The Primacy Bias in Deep Reinforcement Learning*, [paper](https://proceedings.mlr.press/v162/nikishin22a/nikishin22a.pdf) | Shows persistent effects of early experience and studies periodic partial agent resets in deep RL. | Partial parameter reinitialization differs from restoring a historical model, optimizer, scheduler, random state and data cursor. Cite it as motivation for training-history dependence, not evidence that the current observed effect has the same mechanism. |

Focused searches for RLVR verifier repair and checkpoint rollback did not identify a controlled paper with the exact full-state comparison. This search does not establish priority across all literature. No first-study claim is justified.

## Necessary changes to the attached proposal slides

| Page | Issue | Replacement or action |
|---|---|---|
| 3, 6, 9 | Universal claims that nobody repairs a verifier mid-run or measures what persists after repair | State that prior work studies systematic errors, oracle alternation and post-corruption coding-environment repair; the present experiment tests the specific continuation versus last-clean-state decision. |
| 4, 6, 11 | Egashira is characterized as having no correction experiment | Mention Section 4.6. Separate intermittent oracle access from permanent repair. |
| 7 | Theories are summarized as an always-recovers versus only-rollback dichotomy | Neither conclusion is established for this setup. Frame them as competing empirical possibilities under a finite budget. |
| 7 | Point of no return | Replace with non-recovery within the observed budget. Finite data cannot establish irreversible failure. |
| 7, 12 | Two-point margin, training seeds as population unit, and original planned endpoint | Present the dated protocol amendment. Current inference is conditional on three trained policy pairs, uses paired question resampling and a five-point operational scale. Do not imply the original plan was followed unchanged. |
| 8, 9, 12, 14 | Repair-time sweep, prefix mechanism probe, second error pattern, predictor and broader model scope | Mark these as deferred unless actual separately specified runs exist. The completed study cannot claim to validate a recovery predictor or an error-duration law. |
| 9 | Promised general decision rule choosing continuation or rollback | Replace with evidence for the evaluated setting. A usable general rule requires independent validation across repair timings, fault strengths and model settings. |
| 13 | The random arm is described as globally rate matched across training | Clarify matching against the systematic counterfactual on that arm's current batch; show actual exposure per arm. |
| 14 | Estimated compute presented as a sufficient resource argument | Replace estimates with measured tokens, executed updates, GPU time, evaluation time and restoration overhead. |

Suggested final research question

After a known numerical verifier fault is permanently corrected, how does restoring the complete last-clean training state compare with continued training in held-out arithmetic accuracy after the same additional rollout rounds?

Suggested contribution statement

We provide a reproducible controlled comparison of continuation and complete-state rollback after a systematic numerical verifier fault. The evaluation separates clean-control gaps from loss of pre-fault competence, retains a random-error control, and reports conditional question uncertainty and actual resource use. Conclusions apply to the tested model, error rule and training schedule.

## What the present evidence can establish

The two qualification seeds show larger development deficits than the first fresh research seed. That discrepancy is an important reported limitation. It does not invalidate the prespecified endpoint, but it prevents describing all runs as recovery from substantial damage. For fresh seed 1173, the reported clean-minus-faulty gap is 2.20 points, below the frozen discovery threshold. Recovery time must remain unassigned under the all-seed gate. A clean-control gap can reflect missed improvement rather than loss of previously demonstrated competence.

Full-state rollback resets random state and data order as well as weights and optimizer. Consequently, exact replay of clean round 35 at rollback external round 65 is expected. Verifying this identity validates implementation; it is not an independent discovery about superior recovery. The primary comparison evaluates two complete strategies with different retained histories. It does not identify which reset component explains a difference.

## Conference-readiness assessment

[NeurIPS 2026 reviewer guidance](https://neurips.cc/Conferences/2026/ReviewerGuidelines) evaluates technical quality, clarity, significance and originality. It permits new insights from existing methods, but asks whether the work is complete and claims are supported. Its negative-result guidance asks for deeper analysis than an experiment failing to meet expectations. These criteria are useful review questions, not a promise of acceptance or a substitute for this course's actual rubric.

| Review question | Current assessment | Concrete evidence still needed |
|---|---|---|
| Is the research question clear? | Yes after narrowing the original proposal | One explicit primary question and endpoint throughout paper and slides |
| Is the claim new enough? | Plausible narrow empirical comparison; broader novelty claims fail | Accurate six-paper comparison and a substantive result that changes understanding of the operational choice |
| Is the evidence complete? | Not established by the inspected interim records | All prescribed seeds and branches, final independent scoring and inventories, full endpoint analysis |
| Is the finding robust beyond the case? | Not yet | Independently specified replication across another model or task, with enough training seeds to assess seed variability |
| Does the analysis explain the outcome? | Operational controls are strong, mechanism evidence limited | Measured exposure, useful-gradient frequency, actual costs and a clear explanation of the development/fresh discrepancy |
| Is there a defensible practical conclusion? | Only a setting-specific comparison is supportable | Equal-budget results and actual compute, plus clear assumptions about last-clean-state availability |
| Is a negative outcome informative? | Potentially | Precise effect bounds and evidence distinguishing weak fault exposure, lost improvement, rapid recovery and no measurable regression |

## Highest-value extensions after the frozen study

Do not add these to the current run or alter its original analysis after seeing outcomes. Retain it in full. Specify new questions, development choices and fresh evaluation data before collecting a follow-up.

1. Independently replicate the main decision under another model or task where verifier defects have practical meaning. This tests whether the outcome is specific to the small arithmetic setup.
2. Compare a small set of prespecified repair times and post-repair budgets. This can map when rollback repays its discarded training, while reporting token and time costs rather than merely round counts.
3. If the strategy difference is reproducible, use separate state-component ablations, such as weights-only rollback versus full-state rollback. This can distinguish a useful operational policy from an unsupported mechanism explanation.
4. Diagnose development-to-fresh differences using the existing saved records first. Compare observed wrong-answer opportunities, false rewards, nonconstant reward groups and pre-fault retention. Any threshold or predictor discovered here must be evaluated on new runs, not certified on the data that suggested it.

Course value comes from a clear question, critical comparison with prior work, valid experiment, honest interpretation and reproducible deliverables. Completing these is more valuable than adding many weakly motivated runs or new features.

## Retrieval record

Fresh web references for the parent to reopen before citations are `turn425932602view0` and `turn775438088view1` for Egashira; `turn425932602view1` and `turn775438088view2` for Lu; `turn425932602view2` and `turn775438088view4` for Shao; `turn425932602view3` and `turn775438088view3` for Cai; `turn573899507view0` for Moya; `turn715014681view0` for Nikishin; `turn572997379view0` for official review criteria. Full URLs are in the table.
