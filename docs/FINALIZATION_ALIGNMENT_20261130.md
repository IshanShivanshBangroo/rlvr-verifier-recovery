# Finalization alignment and verified progress

This record links the attached course materials to the existing frozen recovery study. It changes no model, question, training setting, seed, threshold or analysis. The two attachments are the 17-page slide submission `597_002_IshanShivanshB (1)(4).pdf` and the later four-page midterm `IshanSB_CapabilityRegressionUnderSystematicVerifierErrorsInRLVR (2)(4).pdf`. The later midterm supplies the more specific study commitments. Neither attachment supplies a final page limit or detailed final grading rubric.

## Latest verified observation

At 22:10 Eastern on 30 November 2026 (`2026-12-01T03:10:16Z`), the paid Tesla T4 trainer for run `20261130T053915Z-research-4cdace5f` was active. The manifest contained five of fifteen completed branches, all for seed 1173. Seed 1271 was in the shared faulty prefix, with next round 25 and committed sequence 72. GPU utilization was 41% and reported memory use was 2,511 MiB. The reporting cell remained queued.

The latest verified Drive backup was `20261201T024517946870Z.zip`, captured at committed sequence 63. All 64 receipt-listed files were present. Its size was 154,709,144 bytes and its SHA-256 was `3f3c468a622e8ed9e25731f96c713d6cd31c9bf9ae1ed82b41e73a0cd3b542cb`; Drive readback was verified. This backup predates the live sequence-72 observation. The historical sequence-47 backup and paid restart remain in [PAID_T4_RESUME_20261130.md](PAID_T4_RESUME_20261130.md).

A fresh check at 22:13 Eastern (`2026-12-01T03:13:01.149678Z`) independently verified the archive byte count and SHA-256, then verified the byte count and SHA-256 of every one of the 64 receipt-listed files. The live manifest still showed committed sequence 72, five completed branches and seed 1173 complete. Seed 1271 remained in the shared faulty prefix with next round 25. Trainer process 3322 was active, with process state `Rl` and observed CPU use of 98.7%. The finalization cell retained its `pending` class in the notebook interface. These observations confirm continued execution and queued reporting at that time; they do not mark seed 1271 or the full study as complete.

The observations above establish progress and a usable saved state. They do not establish a complete endpoint, successful final audit or final paper integration.

## Attachment commitments and frozen implementation

| Commitment in the submitted materials | Existing implementation and required reporting |
| --- | --- |
| Primary interest in persistence after permanent verifier correction and comparison of rollback with continuation | Retain the three fresh seeds and all five frozen conditions. Report the fixed final addition endpoint for rollback minus continuation after 30 post-discovery rounds, with trajectories and every seed-specific effect. A positive endpoint difference alone does not establish recovery time or broad superiority. |
| Recovery within five percentage points below paired clean performance for three consecutive scheduled evaluations | Preserve the one-sided threshold and all eligibility gates. The frozen run requires a discovery deficit above five points in every seed. Seed 1173 has a gap of 45/2,048, or 2.1973 points, so recovery time remains not assessed even if the full endpoint later completes. Report gaps without assigning a time. |
| Recovery interpretation depends on format, baseline competence, measurement precision and a reproducible deficit | Keep strict correctness, numerical correctness, formatting and truncation separate. Preserve qualification and fresh-study evidence as distinct records. Where a valid recovery onset precedes the first scheduled observation, its timing is bounded by that observation; it is not an exact measured instant. This timing interpretation does not override the failed gate in the present run. |
| Secondary measurement of a neighboring task receiving no training reward | Report the frozen subtraction results as adjacent-task exploratory outcomes. Subtraction appears in the fixed prompt example, so the manuscript must distinguish absence of reward from absence of exposure. Do not replace the addition primary endpoint with a favorable secondary result. |
| Exploratory correct-sample predictor | Preserve this as an exploratory commitment. Clearly distinguish a completed supported analysis from a deferred question. Do not infer its result from the earlier offline advantage calculation or from group-variation summaries alone. |
| Initial model and replication plan | Explain the documented move from the initial 1.5B proposal to pinned Qwen2.5-0.5B-Instruct in FP32 with rank-eight LoRA. Explain expansion from the midterm plan of five branches for one seed and three for another to three seeds with five branches each. Preserve the historical proposal and the frozen implementation records. |
| Valid training comparisons after the poor-format pilot | Keep the original inference pilot separate from later prompting, calibration, qualification and real policy updates. Offline changes in calculated advantages are not evidence of learned behavior. |
| Comparable intervention budgets | Report equal post-discovery rollout rounds together with actual tokens, optimizer updates and measured time. The random condition matches the systematic counterfactual count on its own sampled batch. Once trained branches differ, their cumulative false-reward exposures need not match. |
| Transparent interpretation | Retain all seeds, null and negative outcomes. Do not claim impossibility, general capability loss or a general rollback benefit. Record the repair-time sweep and prefix probe as deferred unless separately completed evidence exists. |

The frozen design is recorded in [T4_RECOVERY_PROTOCOL.md](T4_RECOVERY_PROTOCOL.md) and [ACTIVE_T4_STUDY.md](ACTIVE_T4_STUDY.md). The fixed primary estimand averages paired rollback-minus-continuation correctness over three trained policy pairs and 2,048 common addition questions. Question IDs, including their complete seed vectors, are resampled jointly 19,999 times with PCG64 seed 87103265. The primary percentile interval is conditional on those trained policies. Preserve the separately specified Hoeffding sensitivity bound and the three seed-specific exact McNemar tests with Holm adjustment.

## Required completion evidence

The following checks must use this exact run and its frozen inputs. No missing seed, branch or question may be removed, replaced or imputed to satisfy completion.

- Require `manifest.json` to report `completed`, seeds 1173, 1271 and 1379, and all fifteen completed branches.
- Require `results/recovery_primary_analysis/primary_analysis.json` to report `completed`, the matching run ID and matching input hashes. Retain its complete endpoint diagnostics, per-seed tests, interval and sensitivity outputs.
- Require `results/recovery_trajectory_analysis/audit.json` to report `passed`, with the matching run ID, source manifest and complete `recovery_diagnostics.json`. Preserve every failed discovery gate and the resulting unassigned recovery time.
- Require exact clean-round-35 versus rollback-round-65 saved-state replay for every seed. Check the scientific model state, optimizer, scheduler, RNG, data cursor, update count, predictions and corresponding rollout records. This verifies restoration; it does not establish an accuracy benefit.
- Require the supplemental audit to pass independent screening reconstruction, selected-cohort coverage, raw scoring, batch-level reward checks and computation accounting.
- Inspect every seed's `random_assignment_replay.status` and require `passed` before stating that saved random assignments were exactly reproduced. The current auditor can record `not_checked_python_version_differs` inside an otherwise passed supplement; that status is insufficient for this claim. Use the matching recorded Python runtime for the check.
- Require `research_completion.json` to report `completed_and_audited`, the matching run ID and a full raw-evidence archive whose byte count and SHA-256 are verified from Drive.
- Require `finalization_completion.json` to report `completed`, unchanged scientific inputs and a separately verified final-analysis archive. Inspect every stage and retain any failed attempt with its error and outputs.
- Inspect the generated tables and rendered figures for complete question coverage, correct branch labels, uncertainty, shared fault history and same-round restoration. Software fixtures and successful rendering do not supply experimental observations.

The original monitor owns training, the frozen analyses and full raw-evidence export. The queued supplement in `tools/finalization/` then performs audit and reporting work without new model calls. If a reporting correction is necessary, preserve the failed output and use a new output directory. Preserve the frozen scientific source and completed raw records.

## Manuscript integration after verified completion

The queued pipeline writes a separate completed-run report. It does not automatically revise `paper/RLVR_Verifier_Study.md`. Its output includes `report/COMPLETED_STUDY_REPORT.md`, HTML and, when the PDF dependency is available, PDF; endpoint and trajectory figures; exact CSV tables; and provenance receipts.

1. Verify the completion receipts, archives and all per-seed audit details before importing numerical results. Retain the current manuscript as the dated account of the evidence it originally reported.
2. Add the actual fixed-budget endpoint estimate, interval, sensitivity bound and all seed-specific effects. Present both branch accuracies and the direction and size of their difference, including null or negative findings.
3. Revise the abstract, RQ3 and methods to describe the now-observed evidence only if completion is verified. Explain model, replication and measurement amendments from the attached plan, with links to the preserved records.
4. Update Results sections 4.3 and 4.7 to include the completed fresh-seed trajectories and endpoint. Preserve the discovery-gate failure and state explicitly that recovery time was not assessed. Keep qualification and research questions and policies distinct.
5. Add the audited endpoint and trajectory figures with exact source tables, sample counts, metric definitions, uncertainty labels and complete branch coverage. Show the shared faulty history and the restored state at the same discovery round.
6. Revise the discussion, limitations and conclusion to fit the observed endpoint without claiming an effect over unseen training seeds, general tasks or model families. Distinguish the clean-control gap from loss relative to the pre-fault checkpoint.
7. Preserve the sixteen-implementation inference study and its post-hoc diagnostics as separate evidence. Additional inference outputs do not supply missing training, persistence or recovery measurements.
8. Update the provenance appendix, data receipt, current README and scope summary to the verified evidence. Keep historical dated reports and failed attempts. Remove obsolete operational statements from current summaries without rewriting the historical records.
9. Render the updated manuscript with `paper/render_source/render_paper.py`, check every page and figure, and verify that all displayed numerical claims match the audited tables. The renderer uses original workspace-relative receipt and preview directories, which must exist for reproduction.

The final submission can report the evidence actually established, including failed gates and unresolved questions. Completion of software checks, the number of models and an active GPU process do not determine a course grade or publication outcome.
