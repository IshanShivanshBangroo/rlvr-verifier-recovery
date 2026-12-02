# Completed late-verifier-correction follow-up

Verified on 1 December 2026. Training completed at 13:04 Eastern, the audited evidence export completed at 13:04:59, and an independent frozen-analysis replay completed at 13:34:45. All twelve seed-branch trajectories are complete. No new model calls or training were made during reporting or replay.

## Evidence

Private notebook and Drive access are managed separately. The archive identities and restoration instructions below identify the evidence without distributing access links.

- [Executed results notebook](../notebooks/Completed_RLVR_Results.ipynb)
- [Exact tables, figures, source and reproduction documentation](../studies/late_repair_20261201/completed/)
- [Byte-identical raw replay receipt](../studies/late_repair_20261201/completed/reproduction/run_proof/REANALYSIS_VERIFIED.json)
- [Code audit and future-run resume guard](../studies/late_repair_20261201/completed/reproduction/CODE_AUDIT.md)
- [Publication assessment](../studies/late_repair_20261201/completed/reproduction/PUBLICATION_ASSESSMENT.md)

The completed run contains 360 added rollout rounds, 147,456 evaluation responses and 23,040 training responses across the same three original source histories. Independent rescoring found zero disagreements. The runtime preflight records passed status, identical responses across the tested batch sizes, and no new held-out responses or updates during preflight. All seven analysis tables and both receipts were reproduced byte for byte by rerunning the frozen analysis and audit on the raw records.

The 234,806,036-byte archive `late_repair_completed_evidence_20261201.zip` has SHA-256 `346dde1f2c50430cedf75f3d10c40466ffde021aa5d8002deb5c341f5606b393`. Local and Drive copies matched; all 94 ZIP members passed CRC verification. The original 468,397,961-byte source archive remains separate with SHA-256 `482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807`. Neither large raw archive is embedded in the Git notebook. Both are required for a complete fresh raw audit, as described in the notebook.

## Findings and limits

The frozen late endpoint is rollback minus continuation -1.6276 percentage points, conditional bootstrap interval [-2.2461, -1.0254] and Hoeffding sensitivity interval [-7.6296, 4.3744]. Mean addition accuracy is 90.902% for rollback and 92.529% for continuation. Full-state rollback first qualified at round 0 and was confirmed at round 20 in all three histories; continuation qualified at round 10, confirmed at 30, in one history and was right-censored at round 30 in two. All repair branches were within five points of clean at the final check.

Rollback has the smaller time-averaged deficit, 1.137 versus 3.887 points. Continued faulty rewards produce a final mean accuracy of 73.779%, compared with 92.497% for clean. These are conditional results from one small model, one trained numerical fault and three selected histories. Equal rollout rounds do not imply equal compute. Restored state and retained training depth change together. The original null primary result and failed recovery gate remain unchanged.

## Reporting status

The code, frozen inputs, saved records, completed analysis and result figures are now available for review. The current publication assessment separates the bounded empirical finding from optional future experiments. The dated paper, poster and presentation PDFs incorporate the completed results; their sources and artifact references are retained in the [late delivery record](../studies/late_repair_20261201/completed_delivery/DELIVERY_STATUS.md). The final video and course submission status remain unverified.

The source and results of the completed experiment are unchanged. A separate wrapper rejects failed preflight receipts before any future resume. It is not used to alter or rerun this completed study. Changes remain on the existing review branch with a checked head lease; repository visibility and main are unchanged.

## Continuation verification, 1 December 2026

The original runtime `preflight.json` has been recovered from the preserved 94-member completed archive. Its 249,074 bytes match the previously recorded SHA-256 `a3f347a16c3f58ba3323cac83049163403199d34258515856a5eae693c87483e`. The [full record](../studies/late_repair_20261201/completed/reproduction/run_proof/preflight.json) now accompanies the historical summary. The [recovery receipt](PREFLIGHT_RECOVERY_20261201.json) identifies both archives and the checks. This is recovery of an existing receipt, not a new preflight execution.

A fresh CPU replay reproduced all seven follow-up tables and both analysis/audit receipts byte for byte. Independent rescoring checked 147,456 evaluation and 23,040 training responses with zero disagreements, and all 25 required original source files matched the frozen hashes. The 62 files in the preceding release matched their recorded bytes, and all 13 default notebook code cells passed a new local execution. The [continuation record](CONTINUATION_RECORD_20261201.md) maps the recovered evidence, course requirements and remaining submission work. No new experimental responses or training updates were produced.

## Historical launch record

The record below is retained as history and is superseded by the completion account above.

# Late-verifier-correction follow-up

Status as of 1 December 2026, 10:38 Eastern. The experiment is running; its final results and revised paper are not yet complete. The first clean branch has executed all thirty new rounds and its scheduled endpoint evaluation. Later branches remain pending. Interim results do not change the frozen design.

## Scientific purpose

The completed original study found an exploratory 9.391-percentage-point deficit after uninterrupted faulty training. Its earlier intervention at round 35 did not meet the discovery-deficit gate, and its fixed rollback-minus-continuation endpoint was 0.146 points with a conditional 95% interval of [-0.456, 0.749]. Recovery time remains not assessed for that study.

The separate follow-up tests permanent correction with continuation against full last-clean-state restoration after the longer fault exposure. It includes clean and never-corrected controls, all three existing training histories, 30 new rounds per branch, and 4,096 fresh questions excluding 6,703 previously recorded operand pairs. This is a conditional follow-up chosen after original results, not new-seed replication. The protocol retains every seed and outcome. No favorable result is guaranteed or required.

The protocol and code were committed before new responses as `140fe209a2fe4c01e720cf929d9f1719bc8dbd39`. The full question set and frozen preparation were subsequently retained under `studies/late_repair_20261201/prepared/`; their exact hashes were already bound by the original commit. All 25 prelaunch tests passed. The live runner verified the recorded runtime and batch compatibility before fresh generation.

## Execution and evidence

- Started 2026-12-01T15:24:57.713672Z on Tesla T4 using the existing purchased balance.
- Current run `/content/rlvr-late-repair-run` and log `/content/late_repair_pipeline.log`.
- Frozen preparation `/content/rlvr-late-repair-prepared`.
- Driver `/content/late_repair_pipeline.py` runs training, independent raw audit, fixed analysis and a hash-verified private archive export.
- Persistent checkpoint snapshots every five rounds are in the dedicated `backups/` folder. `LATEST.json` identifies the last committed snapshot.
- `late_repair_completion.json` records actual state. Only `completed_and_audited`, accompanied by the complete branch inventory, audit and analysis receipts, supports completion.

The fixed schedule is twelve branch trajectories, 360 rollout rounds, 147,456 evaluation responses and 23,040 training responses. These remain expected totals until verified complete. The original completed study is never resumed or modified.

## Finalization

After all branches complete, verify the frozen input identities, full response coverage, independent scoring, shared faulty baselines, primary paired-question analysis and archive readback. Use the separate `reporting/render_followup.py` for figures and a concise numerical report. It requires completed analysis and a passed independent audit; it does not make model calls or recompute statistical choices.

Integrate the actual result into a dated revision of the existing paper and presentation. Preserve the original report. The primary endpoint remains distinct from the prespecified trajectory and cost summaries. A zero-crossing interval does not establish equivalence. Conditional intervals do not estimate new training-seed variability, and equal training rounds do not mean equal computation. Full-state rollback evaluates a whole recovery strategy rather than isolating optimizer state.

The course's research track asks for a meaningful advance in understanding, clear comparison with prior work, suitable baselines and metrics, and accurate individual contributions. The follow-up directly strengthens the recovery comparison. No private professor-specific feedback quotation has been verified, and neither a grade nor publication acceptance is assured.

Completion checks are scheduled hourly from 11:30 through 16:30 Eastern on 1 December. They continue auditing and report integration after the running experiment finishes. The final check must explicitly report unresolved work rather than silently marking it complete. Main remains unchanged; commits use the authorized review branches with checked head leases.

