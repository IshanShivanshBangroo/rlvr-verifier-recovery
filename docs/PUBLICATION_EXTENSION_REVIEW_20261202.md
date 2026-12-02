# Publication and extension review

2 December 2026. This is an assessment of the completed evidence and the prepared extension. It contains no new model results. Passing software tests is not scientific completion, and no conference outcome can be guaranteed.

## Defensible contribution

The strongest question is practical and specific: after a verifier defect is found and corrected, which training state should be retained under a stated future budget?

The completed evidence is an audited case study of that decision. The original comparison was inconclusive, with rollback minus continuation of +0.15 percentage points. A separately selected late repair point produced a different measured tradeoff: rollback stayed closer to clean performance over the observed window, but continuation finished 1.63 points higher after 30 additional rounds. The strategies were nearly tied at round 20. The late comparison reuses three histories and is retrospective; it is not a fresh independent confirmation of the original hypothesis.

A defensible extension would establish how that decision changes with retained training, optimizer state, fault exposure and diagnostic information. The contribution would be the controlled evidence and a tested decision rule. Neither checkpoint restoration nor the observation that faulty rewards can damage performance is new.

## What the primary papers already cover

| Source checked | Relevant prior contribution | Consequence for this study |
| --- | --- | --- |
| [Egashira et al., version 3](https://arxiv.org/html/2605.02909v3), sections 4.3, 4.4 and 4.6 | Systematic and asymmetric numerical false positives, conditional-advantage diagnostics, and intermittent use of an exact verifier. The benefit of exact feedback depends on the error pattern and frequency. | Numerical faults, damaged learning and corrective feedback are established. The new question must concern the post-correction state decision and its budget, not discovery of the fault phenomenon. |
| [Moya, Thornley and Lin](https://arxiv.org/pdf/2609.35677), sections 4, 5 and 6.2 | Limits of verifier-only information, audit-based correction under stated conditions, and a language-model experiment with partial auditing. | Independent correctness labels are justified, but exact scoring alone is not a novel repair method. Their assumptions do not automatically provide guarantees for the finite-step experiments here. |
| [Lu et al., version 1](https://arxiv.org/html/2611.32037v1), section 6.3 and Table 3 | Online environment repair is activated from a corrupted checkpoint in the Mid-Extinction condition. Training-pool exploitation falls, while some held-out exploitation persists. | The body confirms post-corruption rescue. It does **not** describe restoring an earlier clean model checkpoint in that condition. Use this precise distinction rather than claiming repair or persistence has not been studied. |
| [Asadi, Fakoor and Sabach](https://arxiv.org/abs/2306.17833), abstract | Optimizer-state resetting has already been studied in deep RL, including the effect of inherited moment estimates. | An optimizer-reset experiment needs an RLVR-specific finding and controls. The reset operation itself cannot carry the novelty claim. |

This targeted review does not establish priority over the entire literature. It identifies direct overlaps that a submission must address.

## What the prepared tests can establish

The earlier design proposal remains a planning document. The executable specification is `studies/retained_training_extension_20261202/protocol.md`, with its frozen manifests. The latter uses 128 questions per task for the spread panel, a separate 2,048-question primary matched-depth endpoint, 1,024 target questions per new history, and five predictor features. These differ from the initial proposal; report the actual frozen specification.

- **Clean35 control:** fills the missing fresh-holdout reference and permits an exact descriptive decomposition of the old endpoint difference. It remains post-hoc. The decomposition is not causal mediation.
- **Rollback extended to retained round 95:** asks whether 60 extra correct-reward rounds close the old gap. It matches retained rollout depth while giving rollback more future work. It does not equalize compute, successful optimizer updates or the histories' reward exposure. The separately frozen 2,048-question target endpoint improves conditional precision; the six-task spread panel retains 128 questions per task.
- **Optimizer-state intervention:** can estimate the effect of the defined reset at fixed starting weights and a controlled future schedule. Its interpretation must include everything reset, including Adam counters or scheduler changes. A clean-state reset comparison helps distinguish a fault-specific interaction from a general reset benefit.
- **Six-task panel:** broadens the subtraction-only check to specified arithmetic and format tasks. It does not establish preservation of language, coding or general reasoning. An interval containing zero does not establish absence of meaningful spread.
- **New-history predictor:** the proposed 24 development and 12 test histories allow a limited test on new seeds within one model and two specified numerical faults. Both fault types appear in development and test. This is not unseen-fault-family or cross-model generalization.

## Remaining requirements for a strong submission

1. **Complete the experiments and preserve adverse outcomes.** Qualification, preparation and a pending GPU job contribute no endpoint evidence. Publish every scheduled condition, interruptions and exclusions, with independent scoring and lineage checks.
2. **Earn a substantive conclusion.** A larger run count alone is insufficient. The result should explain when the repair choices differ, or establish a useful boundary on a claimed benefit. The immediate advantage of loading a clean checkpoint is expected and cannot serve as the main discovery.
3. **Use independent histories for population claims.** More questions tighten conditional evaluation uncertainty; they do not replace new training histories. Twelve held-out histories can still leave policy comparisons inconclusive. Declare the relevant uncertainty and power limitations before outcomes.
4. **Test whether prediction adds value.** Evaluate achieved accuracy and regret against constant policies. A simple diagnostic-threshold or exposure-only policy, selected using development histories, would also test whether the multifeature model contributes beyond an easy rule. Freeze the feature pipeline and decision rule before opening test outcomes. The duplicate accepted-wrong/acceptance-gap feature in the early proposal has already been removed from the executable design.
5. **Match claim breadth to replication.** A general repair recommendation needs prospectively held-out fault families, a second model and a non-arithmetic setting, or comparably strong evidence for its stated domain. The present matrix can support a narrower result. The separate cross-model inference survey does not demonstrate cross-model training recovery.
6. **Update the paper after analysis.** `paper/RLVR_Recovery_Study_Draft.md` now brings the original +0.146-point comparison and the retrospective late −1.63-point result into one account. It uses the author's singular voice and keeps the new prospective studies pending. Completed extensions must be added with their actual outcomes; they must not replace the original null comparison or hide adverse findings. The earlier manuscript is retained as a historical account.

The current work has useful exact evidence and unusually explicit interpretation limits. The prepared extension addresses several real gaps. Publication strength will depend on the completed findings, how narrowly their claims are drawn, and whether they add a clear lesson beyond the prior work above.
