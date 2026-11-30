# Finalization review, 30 November 2026

The controlled training experiment remains incomplete in the verified evidence. At the current 30 November check, Colab refused the T4 connection because GPU usage limits had been reached. No completed research primary endpoint or completed-run audit was verified. The two-seed T4 qualification is complete and its original raw records, analyses and checkpoints remain retained. The new review adds independent completion checks and corrects report wording. It does not change the frozen experiment or establish a completed primary result, publication readiness, or a particular course grade.

## Observed study status

Historical notebook output observed at 03:35 Eastern on 30 November showed the first research seed, 1173, in random-control round 49. Retained output is not evidence of a currently active process or a completed run. The run is `20261130T053915Z-research-4cdace5f`. Its three seeds and five conditions must finish before the prespecified primary analysis can accept it. See [ACTIVE_T4_STUDY.md](ACTIVE_T4_STUDY.md).

The first seed's saved discovery gap is 45/2,048 addition questions, or 2.1973 percentage points, between clean and faulty conditions. This partial observation fails the required discovery deficit above five points. The all-seed recovery gate therefore cannot pass. Recovery time is **not assessed**, rather than set to zero or reported as a censored recovery failure. The final rollback-versus-continuation endpoint remains to be computed from the completed prescribed run.

The frozen recovery criterion is a one-sided threshold of accuracy no more than five percentage points below clean at **three consecutive scheduled evaluations**. Pointwise paired intervals are checked separately. Neither the threshold crossing nor failure to reject a difference establishes equivalence. Earlier prose describing two checks was a reporting error; the protocol and scientific code already require three.

## Checks executed in this review

| Check | Observed outcome | Scope |
|---|---|---|
| Full repository software suite | 279 passed in 27.31 seconds; no skips | Includes the historical data and three runtime-projection tests. |
| Original frozen follow-up software suite | 276 passed, one skipped | The skipped historical-data check needs an archive omitted from the code-only package. |
| Existing focused statistical tests | 44 passed | Primary inference, recovery decisions, endpoint sensitivity and qualification analysis. |
| Current completion, report and orchestration tests | 29 passed | Includes the prior checks plus two chart tests for the shared fault path, same-round restoration, and missing or duplicate observations. |
| Current partial-snapshot independent scoring | 6,462 selected responses; zero discrepancies | Saved addition responses, including the fixed screened cohort; not a completed primary endpoint. |
| Complete qualification analysis rerun | Completed successfully, including checkpoint gates | Reanalysis of retained qualification evidence; no new training or inference. |

These test sets overlap and must not be summed as independent evidence. The historical validation and queue receipts, including their original 27-test record and bundle hash, are preserved without modification. The new record is [validation_review_20261130.json](../tools/finalization/validation_review_20261130.json). Passing fixtures checks implementation behavior; it does not supply additional real-model results.

GitHub retains the source, readable analyses, figure tables and provenance receipts. Full raw records and model states remain in the [identified evidence archives](EVIDENCE_ARCHIVES.md); restoring those archives is required for every-byte audits. Omitting large duplicated evidence from Git does not discard or modify the original experiment.

The statistical review confirms that the frozen primary analysis jointly resamples 2,048 common question IDs across three fixed policy pairs. It does not count 6,144 seed-question rows as independent training replications. The 19,999-resample bootstrap, its fixed random seed, the conservative Hoeffding interval and the three seed-specific secondary McNemar tests with Holm adjustment remain unchanged. The primary estimate concerns these fixed policies; it is not an estimate over future training seeds.

## Additional checks awaiting the completed run

The standalone audit under [tools/finalization](../tools/finalization/) supplements the frozen analyzers. Supporting methods and source-review notes are under [review_20261130](review_20261130/).

- Reconstruct the independent 128-question competence screen from all eight samples per question, verify the seven-of-eight selection rule, and require complete selected-cohort coverage at every scheduled evaluation. This is an operational selection rule, not proof that every selected question has an underlying success probability above 80 percent.
- Verify that random rewards preserve correct answers, match the systematic counterfactual count on the random arm's own batch, and identify rounds with genuine placement choice. Replay saved Python RNG draws in the recorded runtime when checkpoint state is available. Different trajectories may accumulate different false-reward counts, so the comparison does not isolate placement at equal realized exposure.
- Compare clean round 35 with rollback external round 65 for predictions, tokens, rollouts and complete scientific checkpoint state. Branch metadata is excluded from logical state equality. Exact replay validates restoration; it does not establish an accuracy benefit.
- Deduplicate evaluation time repeated across task and cohort summary rows. Separate segment costs, post-discovery costs and total incurred work. Do not add branch elapsed time to its already included components. Include the faulty-window work later discarded by rollback. Equal rollout rounds do not imply equal tokens, optimizer updates or runtime.
- Require complete lineage, raw-record scoring, endpoint coverage and source checks before writing a successful finalization receipt. An incomplete or failed run must remain identified as such.

The supplement performs no inference or policy update. Its completed-run output is still pending. Partial-run diagnostics may help locate errors but cannot substitute for its required completed-run validation.

## Remaining interpretation limits

Qualification and research results remain separate. A clean-control gap must be distinguished from a loss relative to the pre-fault policy. Independent screening and a larger test set improve measurement but do not supply additional trained seeds. The study uses one small model family on controlled decimal arithmetic; subtraction is exploratory and appears in a fixed prompt example despite receiving no training rewards.

The contribution is the controlled comparison of permanent verifier repair with continuation against complete-state rollback, with explicit retention and cost measurements. Existing work already studies numerical verifier faults, mitigation and post-corruption repair. A focused literature review does not establish first-ever priority. No recovered course instruction requires models from every free provider; inference-only provider calls would not replace this training-state comparison.

Finish the frozen run, preserve all outcomes, execute the frozen analyses and the supplemental completion audit, then revise the report and figures from those outputs. Current tests and partial observations do not justify calling that work complete.


## Report-only trajectory correction

The completed-report renderer previously showed only final branches and omitted the shared faulty history. It now includes the clean prefix and shared systematic-fault observations at rounds 15, 25 and 35, marks fault onset after round 5, and shows the faulty and restored states at the same round 35. Restoration is represented by a separate dotted segment and a distinct marker. Connecting lines are visual guides, not measurements of behavior between scheduled checks. Required observations must exist exactly once. The correction changes presentation and its tests only; all scientific inputs, frozen dependencies and primary calculations remain unchanged.

The reviewed renderer and tests are in [tools/finalization](../tools/finalization/). The [current independent notes](review_20261130/current/) record the methods, statistical, literature and Cloudflare checks. These findings support transparent reporting of the verified evidence and the unresolved endpoint.

## Separate inference study

The [sixteen-implementation verifier-susceptibility protocol](../studies/verifier_susceptibility_20261130/protocol.md) was committed as `a4ccbf6` before response collection. The amended eighty-question comparison is now complete, with 1,280 saved responses and independent scoring and interval checks. See [the final paper scope](FINAL_PAPER_SCOPE_20261130.md) for the completed findings, resource amendment and two exploratory follow-ups. This separate study asks an inference-time question using new model responses. It performs no policy update and cannot establish training regression, persistence or recovery. Its outputs and conclusions remain separate from the frozen T4 experiment, whose missing primary endpoint still requires completion and audit.
