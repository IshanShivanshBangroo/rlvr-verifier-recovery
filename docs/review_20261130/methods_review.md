# Independent review of the frozen T4 study

Reviewed 30 November 2026. This review inspects saved source and preparation evidence. It makes no new model calls and changes neither the active experiment nor its frozen analysis.

## Overall assessment

The current design can support a narrow comparison of permanent verifier correction with continued training against complete pre-fault-state rollback, conditional on three specified trained policy pairs and a fixed arithmetic generator. The design is materially stronger than the early pilot. It has real policy updates, an active count-matched random control, separate competence-screening responses, substantially larger held-out sets, and a frozen conditional endpoint analysis.

It cannot establish superiority across a population of training seeds, model families, domains, or verifier faults. A successful software audit does not establish capability recovery. Finishing the prescribed run and reporting its actual endpoint is necessary before a completed-study claim.

The local guarded preparation contains 47 checksum-bound files. All 47 matched their saved hashes. The frozen protocol hashes match the current primary analyzer, independent scorer, and inventory auditor. No scientific source or configuration was edited during this review. PyTorch is absent in this local environment, so no claim of running the full software suite or checkpoint deserialization is made here.

## Corrections required in downstream reporting

1. **Three recovery checks.** The frozen `protocol.md` and `scripts/analyze_experiment.py` both require three consecutive post-repair evaluations. The interim report's reference to two checks is a reporting error. The midterm and current executable criterion agree on three. Do not describe this as an intentional protocol amendment.
2. **Not assessed is different from right-censoring.** The recovery analyzer applies its discovery-eligibility gate jointly across the configured seeds. If any seed lacks the required full-test discovery deficit, all recovery-time outputs are `not_assessed`. Right-censoring applies only after eligibility is established and no sustained crossing is observed during the budget. The existing seed-1173 discovery deficit is below five points, so the current run cannot support the frozen recovery-time claim.
3. **The implemented margin is one-sided.** Executable recovery requires branch accuracy minus clean accuracy to be at least -0.05 at all three scheduled checks. It does not require the branch to remain within a symmetric plus-or-minus five-point band. Use the precise phrase “no more than five percentage points below clean.” No equivalence claim follows from this descriptive crossing.
4. **The random branch is corrected after discovery.** `branch_schedule` assigns random rewards only in its 30-round fault window and clean rewards during its 30 post-discovery rounds. Label it “random fault followed by correction” where needed, rather than implying it remains randomly rewarded through the endpoint.
5. **Equal rollout rounds are not equal computation.** Both repair strategies receive 30 new rounds, but rollback discards the learned consequences of 30 faulty rounds and restores the data cursor, RNG, optimizer, scheduler, and model. Actual output tokens, nonzero optimizer updates, generation time, update time, restoration time, and already incurred discarded work must remain separate.

## Four methodological requirements

| Requirement | Implemented evidence | Required current-run checks and remaining limits |
|---|---|---|
| Adequate fault exposure | Thirty faulty rounds with eight questions and eight sampled responses per round. Qualification required at least 16 false rewards, eight affected questions, eight mixed correct/false-reward groups, and actual updates per seed. | Recompute these counts for each new seed. Distinguish actual positive rewards on wrong outputs from counterfactual acceptances. A count threshold is a practical exposure rule, not a statistical proof or guarantee of a five-point deficit. |
| Meaningful random control | Preserve correct rewards. On the random branch's current batch, uniformly sample exactly as many eligible wrong responses as its own systematic counterfactual would accept. | Report opportunities with 0 < K < E, forced positive rounds K = E, zero-reward rounds K = 0, and actual assignments differing from the counterfactual. Compare fresh-run counts with the qualification rules of at least eight choice rounds and five differing rounds. Once policies differ, the arms do not receive equal realized false-reward doses; their comparison does not isolate placement alone. |
| Independent competence screening | Before any update, 128 separate questions each receive eight sampled answers; select questions with at least seven strict successes. Use fresh greedy answers at baseline, pre-fault, and later checkpoints. Screening and evaluation preserve the training RNG state. | Reproduce every selected question from all indexed screen samples; retain the same selected cohort at all evaluation points. A 7-of-8 screen is noisy selection, not a confidence-bound certificate of high underlying success probability. The smaller cohort is secondary and cannot inherit full-test precision. |
| Statistical precision | 2,048 addition and 2,048 subtraction questions, shared across branches and the three seeds. Primary resampling preserves each question's complete three-seed vector. | Report realized interval width and all seed-specific effects. There are 2,048 primary sampling units, not 6,144 independent seed-question units. The frozen 19,999-resample percentile interval concerns question sampling conditional on trained policies. Three seeds do not provide precise training-population inference. |

## Fault mechanism and competence claims

The verifier accepts eligible exact-format underestimates within 10 percent as well as correct outputs. These false rewards can erase the clean contrast within a group by making all sampled rewards equal. `standardized_advantages` then returns exactly zero for that group. A training round may still update because another question group has nonzero advantages. Thus a count of false rewards plus a positive update count does not mean every false reward directly reinforced an incorrect answer.

The existing exposure analyzer already distinguishes erased informative groups, added contrasts, retained modified contrasts, and all-positive wrong-only groups. Include these actual counts in the evidence. Do not label a model a learned exploiter based on reward totals alone. Correct-to-wrong transitions relative to fresh pre-fault measurements, numerical diagnostics, and exact output inspection are stronger evidence for competence loss than a clean-versus-faulty gap, which can also represent slower improvement.

The fixed prompt requests one numeric final line and no rationale. This experiment consequently measures exact formatted arithmetic completion. It does not measure preservation of a particular reasoning method or chain of thought.

## Final checks after the complete export

Preserve the frozen source, full raw run, preparation evidence, and completed export before generating downstream reports. Use new output directories outside the immutable inputs.

1. Run the unchanged trajectory analyzer and frozen primary analyzer. Confirm all three seeds, five branches, all expected rounds, and every frozen endpoint question are present. Check actual audit return codes, not just archive creation or process exit.
2. Independently score all saved outputs. The primary analyzer already invokes the independent scorer, but retain its report and file identities in the evidence package. Saved-record audits do not rerun GPU generation or validate decoded-text/token correspondence independently.
3. Reproduce screening explicitly. The general run auditor checks scored screen records and split roles, but it does not reproduce the entire selected cohort. Reuse `scripts/analyze_qualification_training.py::screen_audit(seed_dir, config, splits, evaluations)` for each research seed. Its function supports these records even though that script's top-level `analyze` correctly rejects research runs. Require 128 complete groups with sample indices 0 through 7 and exact selected-ID agreement; verify the selected set is retained at every evaluation point.
4. Compute the current-run exposure and random-placement diagnostics by seed and phase. Apply the earlier qualification thresholds descriptively without excluding a research seed or altering the primary estimate. Report failures as limits on the corresponding comparison.
5. Run `scripts/check_replay_equivalence.py --run-dir RUN --seed SEED --output NEW_JSON` for each seed. This verifies saved scientific-state equality of clean round 35 and rollback external round 65, including model tensors, optimizer, scheduler, RNG, and cursor. Also compare matched held-out generated texts, token/finish information, and scores at those points. Exact replay establishes restoration behavior, not superiority or recovery.
6. Report the primary addition endpoint, joint conditional interval, three per-seed effects, the prespecified Holm-adjusted secondary tests, and the separate Hoeffding sensitivity interval. Preserve exploratory subtraction even if it is unfavorable. Do not replace addition with a more favorable outcome.
7. Keep all original and failed development runs. Describe the smaller fresh-study discovery effect alongside the larger qualification effect. The stronger qualification was a selection step, not independent confirmation of a broad effect.

The existing notebook monitor schedules the trajectory and primary analyzers, but its saved cell does not automatically perform the selected-cohort reconstruction or all three full saved-state replay comparisons. Those checks remain required for final reporting.

## Suggested commands

Run from the unchanged source root with its `src` on `PYTHONPATH` and the recorded compatible dependencies available.

```bash
python -m pytest -q
python scripts/analyze_experiment.py --run RUN --out NEW_TRAJECTORY_DIRECTORY
python scripts/analyze_confirmatory_primary.py --run RUN --preparation PREPARATION --out NEW_PRIMARY_DIRECTORY
python scripts/check_replay_equivalence.py --run-dir RUN --seed 1173 --output NEW_REPLAY_1173_JSON
python scripts/check_replay_equivalence.py --run-dir RUN --seed 1271 --output NEW_REPLAY_1271_JSON
python scripts/check_replay_equivalence.py --run-dir RUN --seed 1379 --output NEW_REPLAY_1379_JSON
```

No substantive defect was identified in the frozen primary statistical implementation. The separate statistical review checked the joint bootstrap, exact tests, Holm adjustment, and the numerical sensitivity half-width of 6.002 percentage points. These checks do not turn an incomplete run into a completed experiment.

## Questions for a separate future study

If the aim becomes inference across training randomness, prioritize more independent seeds before increasing the number of questions again. If the aim is causal isolation of reward placement, specify a separate dose-controlled design before new outcomes exist; the present on-policy trajectories have different realized error pools and doses. If the aim is generality across models, conduct competence and trainability qualification for a second openly downloadable model and freeze a separate replication. Hosted free inference from multiple providers does not supply the weight updates needed for the current RLVR question and would constitute a different experiment.

All such extensions must retain the present study and its null or smaller effects. They must not replace failed eligibility rules, seeds, or primary outcomes after inspection.
