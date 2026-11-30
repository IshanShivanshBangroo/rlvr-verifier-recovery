# Statistical and reporting review

Reviewed 30 November 2026. This review makes no model calls or training updates. It leaves the frozen source, configuration, protocol and saved experimental records unchanged.

## Finding

The frozen primary estimator and its uncertainty calculation are appropriate for their stated, narrow target. The estimator gives equal weight to the three trained policy pairs, then resamples the 2,048 shared question identities jointly. It does not count the 6,144 seed-question rows as independent training replications. Exact paired McNemar tests and the three-test Holm family are implemented consistently with the protocol. No primary statistical computation was changed.

The remaining scientific limitation is chiefly the scope and maturity of the evidence. A precise conditional result does not establish generality over future training seeds, larger models, fault types or natural-language tasks. The current local archive is a partial checkpoint. A completed primary effect must come from the complete frozen run and unchanged bound analysis, not from this partial archive or a report-rendering fixture.

## Reporting correction implemented

The earlier report figure plotted only the five final branches. It omitted the actual shared systematic-fault history at rounds 15, 25 and 35. This concealed the period most relevant to the research question. Moreover, rollback's branch-start record at external round 35 is already the restored state. It must not be joined to an earlier faulty point as though improvement happened gradually before correction.

The report-only renderer now displays the shared baseline and clean prefix, the complete shared fault segment, fault onset after round 5, correction or restoration at round 35, and a separate dotted segment between the measured faulty and restored states at that same round. A diamond marks the restored observation. The caption states that connecting lines do not establish unobserved behavior or recovery time. Required scheduled observations must all exist; duplicate or missing points are rejected.

Modified files are `finalization_audit/build_completed_report.py` and `finalization_audit/test_build_completed_report.py`. This change affects presentation and its validation only. It does not create additional evidence or alter any endpoint.

## Verified saved evidence

The three analysis dependency hashes still match the frozen protocol. A fresh independent scoring check of the saved partial snapshot reproduced 6,462 selected addition responses with zero score discrepancies, including the fixed screened cohort. Full-test discovery counts for seed 1173 are clean 1,868/2,048, faulty 1,823/2,048 and pre-fault 1,841/2,048. The clean-minus-faulty gap is 2.1973 percentage points; pre-fault-minus-faulty is 0.8789 points.

The first quantity fails the required deficit above five points. Consequently the frozen all-seed discovery gate cannot pass for this run, irrespective of later seeds. Recovery time must remain unassigned. This does not suppress the fixed final rollback-minus-continuation comparison. The reliable cohort cannot replace the primary test set after observing this difference.

The saved exploratory paired-question interval for pre-fault-minus-faulty includes zero. Thus the currently inspected snapshot does not establish a loss of pre-fault competence on the main test set. A deficit relative to an improving clean control is a different result from capability regression.

## Checks executed

- All 29 completion-audit, reporting and orchestration tests passed in the existing Python 3.12 CPU environment with PyTorch 2.5.1. The two added tests check preservation of the complete fault path and same-round restoration, plus rejection of missing and duplicate chart observations.
- All 44 existing targeted tests passed for primary inference, endpoint sensitivity, qualification analysis and recovery criteria.
- The generated synthetic figure was visually inspected. A title-label overlap found during inspection was corrected, and renderer tests were rerun. Synthetic fixture files remain temporary and are not empirical results.
- The default interpreter lacked PyTorch and pytest; using the existing compatible CPU environment resolved that local test dependency issue. No active GPU environment was changed.

## Limits that must remain explicit

1. The question-bootstrap interval is conditional on the three fixed policy pairs. It does not measure training-seed population uncertainty. A narrow interval must not be described as general confirmation across seeds or models.
2. The prespecified Hoeffding sensitivity interval has an unclipped half-width of about 6.002 percentage points and remains separate from the bootstrap. A zero-crossing interval does not prove equivalence.
3. Both uncertainty procedures use an independent-question approximation. Shared arithmetic structure and sampling unique operand pairs should remain stated limitations.
4. Random false-positive matching is within each random branch batch's own counterfactual. Once trajectories differ, their cumulative realized exposures differ. This is not a pure placement-only causal comparison at identical exposure.
5. Full-state rollback restores weights, optimizer, scheduler, random state and data cursor together. Its exact clean-35 versus rollback-65 replay is an engineering identity, not empirical evidence of superiority or an isolated weight-reset mechanism.
6. Equal rollout-round budgets do not imply equal token, update or wall-time costs. Previously incurred faulty work remains part of rollback's cost. The existing supplement correctly avoids repeated evaluation-duration overcounting.
7. Screening at seven or eight successes out of eight is an operational cohort definition, not proof of at least 80% true per-item success. Its results remain exploratory and cannot replace the primary sample.
8. No seed or question should be discarded, no threshold adjusted, and no larger follow-up selected solely to produce a favorable effect. A separate fresh study can address a prespecified limitation after the current run is completed and retained.

## Completion requirements

Wait for the original run and its raw-evidence export. Verify all three seeds, five branches, endpoint coverage, complete inventories, independent scoring, source identities and state replay. Run the unchanged primary and trajectory analyses before the updated reporting supplement. Report every seed effect, both arm accuracies, both primary intervals, secondary Holm results, diagnostics, resource measurements and any failed eligibility checks. A null or adverse final result remains a valid result.

The chart correction makes the completed report easier to assess, but neither test success nor an attractive graph establishes publication readiness or a particular course score.
