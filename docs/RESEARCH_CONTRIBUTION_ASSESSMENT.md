# Research contribution and evidence assessment

The completed work is a small-model empirical comparison of two repair strategies. It does not establish a new recovery mechanism, a validated repair-selection rule or readiness for a particular conference. The useful next question is whether a component of the affected training state causes avoidable loss after permanent verifier correction, and whether measurements taken before repair can identify a better intervention under an explicit resource budget.

## Completed evidence and its limits

| Comparison | Completed finding | Supported interpretation |
| --- | --- | --- |
| Original, three histories | Rollback minus continuation was +0.146 percentage points, with conditional question-bootstrap interval [−0.456, +0.749]. All three discovery gaps failed the five-point damage gate. | The endpoint comparison was inconclusive. Recovery time was not assessed. Neither superiority nor equivalence was established. |
| Later repair, the same three histories | Continuation reached 92.529% exact addition accuracy and rollback 90.902% after 30 further rounds. Rollback minus continuation was −1.628 points, with conditional bootstrap interval [−2.246, −1.025] and Hoeffding interval [−7.630, +4.374]. | The measured endpoint favored continuation for these saved policies. Repair timing was chosen after the original results, so this is an exploratory retrospective comparison. |
| Average signed deficit during late repair | Rollback's deficit below clean was 1.137 points, versus 3.887 for continuation. Its immediate restoration contributed 55.2% of the 2.751-point difference under the fixed summary weights. | Restoration reduced the observed deficit over four checks. This includes a change in starting policy and does not establish faster subsequent learning. |

The interval calculations condition on the selected trained policies. They do not measure variability across new training histories. More questions, saved responses or descendant checkpoints cannot replace those independent histories. The evidence concerns one pinned Qwen2.5-0.5B-Instruct model, rank-8 LoRA, one numerical fault and synthetic arithmetic. The separate sixteen-implementation inference study does not provide sixteen recovery experiments.

The late endpoint retained 95 rollout rounds under continuation and 35 under rollback. Rollback also restored weights, Adam state, scheduler, random state and data cursor together. The observed strategy difference therefore does not identify an optimizer mechanism or a causal effect of training depth. Equal future rounds did not equalize actual updates, tokens or time. Subtraction measurements at two endpoints provide a limited adjacent-task check, not an absence-of-spread or equivalence result.

Sources: [current manuscript](../paper/RLVR_Recovery_Study_Draft.md), [original results](FINAL_RESULTS_20261201.md), [late analysis](../studies/late_repair_20261201/completed/analysis/) and [deterministic reporting audit](../results/reporting_audit_20261204.json).

## Execution status and existing protocols

The live inspection initially found no active Colab sessions. The preserved Drive state contained the earlier optimizer-state qualification, which recorded zero fresh-holdout calls and discarded its single update. A new compatible T4 runtime was subsequently connected, but remounting the private checkpoint folder requires account verification. No scientific qualification or training was launched in that runtime. No completed result for the matched-depth extension, expanded arithmetic panel, optimizer reset or independent-history predictor has been verified. A compatibility receipt, prepared input archive or passed software test is not an experimental result. See the [execution record](EXECUTION_CHECK_20261203.md).

The existing frozen protocols remain unchanged. The [matched-depth extension](../studies/retained_training_extension_20261202/protocol.md) gives rollback additional future work to reach the same retained depth; it does not isolate depth or equalize compute. The [optimizer-state study](../studies/state_repair_extension_20261201/) already includes affected-policy and clean-policy keep/reset comparisons. It tests complete Adam reset, including moments and counters, conditional on the existing source histories.

The [independent-history collector](../studies/retained_training_extension_20261202/COLLECTION.md) is a different design. It collects continuation, controlled rollback, affected-weight reset and clean continuation. It has no clean-weight reset arm, so it cannot estimate whether the reset effect differs between affected and clean histories. Its five behavioral features predict only rollback minus continuation. The reset arm is collected but is not an available action for that frozen selector. These are limits on interpretation, not reasons to silently change its primary target. Its 24 development and 12 held-out histories are a practical pilot matrix, not a power guarantee or a test of unseen-model or unseen-fault generalization.

## Closest primary literature

| Source | Established result and boundary for this project |
| --- | --- |
| Egashira et al., [*Delay, Plateau, or Collapse*, v3, §§4.3–4.6](https://arxiv.org/html/2605.02909v3) | Systematic verifier faults, including asymmetric numerical errors, produce different training outcomes. Aggregate verifier error is insufficient; intermittent exact verification can mitigate some failures. The fault family and corrective feedback are established. |
| Moya, Thornley and Lin, [*Verifier Errors in RLVR*, §§4–6](https://www.elliott-thornley.com/src/writing/verifier-errors-rlvr/) | Additional correctness feedback enables selective control under stated assumptions. The gradient-flow guarantees do not establish finite-step Adam recovery after permanent verifier replacement. |
| Lu et al., [*Online Environment Repair for Coding Agents*, v1, §6.3](https://arxiv.org/html/2611.32037v1) | Rescue begins from an already corrupted checkpoint; training exploitation can disappear while held-out exploitation persists. Post-corruption repair and persistence are already studied. |
| Asadi, Fakoor and Sabach, [*Resetting the Optimizer in Deep RL*, NeurIPS 2023](https://papers.nips.cc/paper/2023/file/e4bf5c3245fd92a4554a16af9803b757-Paper-Conference.pdf) | Resetting optimizer state at objective changes improves the tested value-learning settings. Reset itself is an existing intervention. |
| Ellis et al., [*Adam on Local Time*, NeurIPS 2024, §§4–5](https://proceedings.neurips.cc/paper_files/paper/2024/file/f2733d3b0dde1d74995f35a9cf442d38-Paper-Conference.pdf) | Timestep-only reset can outperform full moment reset; full reset can harm on-policy learning. Timestep reset also changes the effective learning-rate schedule. A reset benefit alone does not establish harmful moment estimates. |
| Deng, Bie and Ponomareva, [*SimHack*, v1, §§4–5](https://arxiv.org/html/2610.28707v1) | Learned training dynamics predict hacking onset and screen curricula on unseen recipes and model scales. Prediction-guided decisions are established; post-correction repair selection is a different target that still needs strong validation. |
| Cai et al., [*Reinforcement Learning with Verifiable yet Noisy Rewards under Imperfect Verifiers*, v5, §3.1](https://arxiv.org/html/2510.00915v5) | Reward corrections have clean-gradient properties under specified stochastic-noise assumptions. Content-dependent errors require qualifications. Verifier correction itself is not new. |

This is a focused comparison of inspected primary sources, not proof of priority. A combination of known faults, rollback and optimizer reset is insufficient by itself to establish a new contribution.

## A testable contribution and a controlled pilot

The core hypothesis is that, after permanent correction, the retained optimizer state changes recovery at fixed affected weights, and that this effect varies predictably across training histories. The alternative is that resetting offers no reproducible benefit, or that any benefit is explained by the effective step-size schedule. All outcomes must remain reportable.

A separate pilot should compare continuation, complete Adam reset, timestep-only reset and a learning-rate restart control at the same affected weights. At minimum, clean histories need keep/reset pairs to estimate the difference between the reset effect after faulty and clean training. That interaction remains conditional on the two resulting weight states; it does not alone locate the effect in a particular moment estimate. If full reset has an effect, subsequent moment-specific interventions can separate first moments, second moments and counters with explicitly defined update rules.

Use the same future prompt order, rollout seed schedule, exact reward rule and declared evaluation schedule within a source history. Record actual updates, tokens and elapsed time, since identical prompts do not make on-policy responses or cost identical. Measure sampled exact-reward gradient alignment, gradient norms and actual update norms to test the proposed explanation. Gradient estimates require uncertainty checks; a standard first-order loss approximation is not a new theorem.

Weight rollback requires its own comparison: restore the pre-fault weights with fresh Adam versus restored Adam, using the common future schedule. Restoring the historical data cursor and RNG is a separate operational strategy. Avoid attributing a bundled restoration effect to one component.

Freeze the pilot, source-history sampling, contrasts, stopping rule and analysis before collecting its outcomes. Use variability across histories and a meaningful effect threshold to plan confirmatory precision. This is a new design proposal. It does not amend, replace or rename an existing primary endpoint, and it has not run.

## Decision evidence required after the pilot

If reproducible intervention differences exist, a separately frozen selector can choose among continuation, optimizer repair and rollback. Essential baselines are each constant action, the best constant action selected on development histories, a development-tuned severity threshold and a short trial of candidate repairs with its cost counted. Compare optimizer repairs with the timestep and learning-rate controls above. Behavioral features alone should be compared with any proposed state diagnostics, using an ablation fixed before test outcomes.

Evaluate achieved exact accuracy at a declared remaining resource budget, including diagnostic and trial costs. Equal retained depth is a secondary operational comparison. Keep whole histories in development or test, seal fitted decisions before releasing test outcomes, report every arm and account for uncertainty across histories. Regret against the observed best arm is descriptive and can be optimistic because the same noisy outcomes select that reference. A held-out fault or model is needed for the corresponding transfer claim.

The scientific value would come from an identified, reproducible state effect and a decision rule that improves on inexpensive alternatives under its stated scope. If the controls remove the effect or prediction does not generalize, the report should state that result. Neither a favorable result nor conference acceptance is a condition for completing the work.
