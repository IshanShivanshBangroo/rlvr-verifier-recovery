# Active T4 recovery study

**Latest verified status at 22:10 Eastern on 30 November 2026** (`2026-12-01T03:10:16Z`). The paid Tesla T4 trainer was active, with observed GPU utilization of 41% and 2,511 MiB in use. The manifest contained five of fifteen completed branches, all for seed 1173. Seed 1271 was in the shared faulty prefix, with next round 25 and committed sequence 72. The reporting cell remained queued. No completed research primary endpoint or completed-run audit was verified.

The latest verified Drive backup was `20261201T024517946870Z.zip`, capturing committed sequence 63. It contained all 64 receipt-listed files and was 154,709,144 bytes, with SHA-256 `3f3c468a622e8ed9e25731f96c713d6cd31c9bf9ae1ed82b41e73a0cd3b542cb`. Drive readback was verified. This backup is an earlier atomic state than the live sequence-72 observation; the two must not be described as the same checkpoint.

The preceding 21:06 Eastern observation recorded four completed branches and a verified sequence-47 backup after resuming the original frozen run from sequence 40. That historical record remains unchanged in [the paid continuation record](PAID_T4_RESUME_20261130.md). See [the attachment alignment and finalization checklist](FINALIZATION_ALIGNMENT_20261130.md) for the remaining evidence checks and manuscript integration.

The run `20261130T053915Z-research-4cdace5f` started at 00:39 Eastern on 30 November 2026. The historical observation at **03:35 Eastern** showed seed 1173 in random-control round 49. This timestamp records the earlier observation only; it is not a statement about present runtime availability.

The [private notebook](https://colab.research.google.com/drive/18JSgYRQAk-UQUonPLLfn4fgt440Pejb3) contains the execution record. Its [private evidence folder](https://drive.google.com/drive/u/0/folders/1y5b46okxd4E_n5BjxfP80ynhOchUZCy3) stores the source packages, checkpoint backups and final exports. Visibility remains private. The original free-runtime attempt was interrupted; the continuation now uses the user's purchased compute units.

## Frozen design

- Qwen2.5-0.5B-Instruct, revision `7ae557604adf67be50417f59c2c2f167def9a775`, FP32, rank-eight LoRA, one Tesla T4.
- Training seeds 1173, 1271 and 1379; split seed 871032.
- Five clean-prefix rounds, 30 fault rounds and 30 post-discovery rounds, unchanged across the declared conditions.
- Clean, never-fixed, verifier-correction, full-state rollback and random-control conditions.
- Eight prompts and eight responses per training round; 32-token generation caps.
- 2,048 addition and 2,048 subtraction test questions, with separate training, development and screening questions.
- Primary comparison and uncertainty are fixed in [T4_RECOVERY_PROTOCOL.md](T4_RECOVERY_PROTOCOL.md). The preparation's original protocol bytes and executable configuration are preserved in `results/prepared_t4_recovery/frozen/`.

The recovery criterion remains **three consecutive scheduled evaluations** with accuracy no more than five percentage points below the paired clean condition. It is a one-sided performance threshold. Pointwise paired bootstrap intervals additionally show whether uncertainty clears that threshold; they do not establish simultaneous or across-seed equivalence. Any prior prose saying two checks was a reporting error, not a change to the frozen protocol.

The preserved first-seed discovery measurement has a clean-minus-faulty addition gap of 45/2,048, or **2.1973 percentage points**. It is below the required discovery deficit above five points. Because the frozen trajectory gate requires a qualifying deficit in every seed, recovery time remains **not assessed** for this run. This is not a censored recovery failure. The separately frozen final rollback-versus-continuation endpoint remains meaningful once every required seed, condition and question is complete. The partial discovery observation does not replace that endpoint.

The guarded preparation passed both the stronger qualification checks and the existing research gate. It found no operand-identity overlap with the supplied preceding development data. Its executable configuration contains no unrun-template notice. The primary analyzer's preparation, dependency and scientific-source checks were also independently exercised before launch.

The measured planning estimate is approximately 8.5 T4 hours, including all scheduled evaluations rather than endpoints alone. It is not a deadline or a guarantee of free-runtime availability. See `results/completed_t4_restore_review/runtime_projection.json`.

## Actual pre-launch replay

`results/t4_real_replay_audit/manifest.json` records a completed real replay in 63.02 seconds. It regenerated the 64 original development responses, performed one actual policy update and compared the complete resulting logical state. Model tensors, optimizer, scheduler, random states, data cursor and optimizer step all matched exactly. Sixteen fresh greedy evaluations also matched. Original input artifacts were unchanged.

This validates one update in the observed environment. Full-trajectory rollback still requires comparison against its corresponding earlier clean checkpoint after the research run finishes. Exact replay does not itself establish a recovery advantage.

On 30 November, the full repository suite passed **279 tests in 27.31 seconds**, with no skips. The original frozen code-only follow-up suite separately produced **276 passed and one skipped**, because it omits a historical-data archive included in the full repository. The full repository also includes three runtime-projection tests. The current focused statistical review passed 44 existing tests and all 29 completion-audit, reporting and orchestration tests. The latter include two added tests for the complete fault trajectory, same-round restoration, and missing or duplicate chart observations. These sets overlap with earlier suites and are not an additive count of independent evidence. The complete qualification analysis was rerun successfully, including checkpoint gates. The new tests use constructed fixtures; they are not additional trained-model observations.

## Preservation and completion

The run's configured output is `/content/rlvr-recovery-followup/results/research_t4/20261130T053915Z-research-4cdace5f`. The notebook monitor and separate backup worker are configured to copy only hash-verified committed states and verify each Drive copy. Backups are scheduled at the first available committed state, approximately hourly, after a seed completes and after training exits. A failed backup is retained and recorded; it is never considered resumable. Configuration of these actions is not evidence that a later backup or final export succeeded.

The monitor uses `research_progress.json`, `research_backup_events.json` and `research_completion.json` for its records. The completion cell is configured to run the inventory/trajectory analyzer and the prespecified primary analyzer only after successful training, then export raw outputs, analyses, checkpoints, logs and attribution in a verified archive. The final completion and export must be checked before being reported as successful. An analysis error remains an error; no missing seed or failed condition is discarded or replaced.

The additional [completion audit](../tools/finalization/) checks independent competence-screen reconstruction and cohort coverage, random-control placement and RNG replay, deduplicated resource accounting, and the corresponding clean/rollback scientific checkpoint states. Those completed-run checks remain pending while training is incomplete. They supplement the frozen analyzers without changing scientific source, configuration or existing results. See [the finalization review](FINALIZATION_REVIEW_20261130.md) and [supporting review notes](review_20261130/).

Before resuming, verify that the original process is no longer writing. Do not start a duplicate writer or rerun all launch cells. Once a compatible runtime is available, restore the same verified committed snapshot with the unchanged code and configuration. GPU unavailability alone does not establish when the original process stopped. The original `/content/rlvr-recovery-followup` paths used by the frozen preparation must remain available. A backup requires `SNAPSHOT_COMPLETE.json` with status `verified_committed_snapshot` and matching file hashes.

## Preserved package identities

| Package | SHA-256 |
|---|---|
| Complete qualification evidence | `fb9f9678e09f85e00a4236a1a4c932501c462c95369c9510585e7b6e1c4a3261` |
| Frozen follow-up code | `a1b9d065be2b18c98c7a6a9b1f54eda89d95ab702da6f8e78989b2ee5dd80211` |
| Replay and guarded pre-launch evidence | `d78eb07ec4a6230468d51ad5b9fa5b4929b31d1cb5a406f0e4bad99612942ca6` |
| Frozen recovery protocol | `f3b5f07f6e548e3660b8a1441f508a1e5a106ee131e920b0ae189a96e585c6ee` |

Model checkpoint tensors are excluded from Git and retained in the private evidence archives. Their hashes and provenance remain in the repository. Do not infer a finished research result from a prepared configuration, an active process or a passed development gate.

Historically, the separate completion cell was inserted after the then-active monitor and visibly queued as pending on 30 November. Its verified bundle is `rlvr_finalization_tools_20261130.zip`, SHA-256 `c1a44253050c77a29c9e43f55b47f373ce52aae60e40b12a50fd94e0b3209570`. That earlier bundle passed 27 audit, reporting and delivery tests in the available PyTorch environment. Its eight reporting tests were also checked with optional PDF rendering. Queue status is recorded in `tools/finalization/COLAB_QUEUE_RECEIPT.json`; it does not establish final execution success.


## Current review supplement

The updated report renderer includes the shared systematic-fault observations at rounds 15, 25 and 35. It marks the faulty and restored observations at the same discovery round and uses a separate dotted restoration segment, so the figure does not suggest gradual recovery before correction. Missing and duplicate scheduled observations are rejected. This is a reporting correction; it changes no frozen response, training input, endpoint or primary analysis.

The current partial-snapshot audit independently rescored 6,462 selected addition responses with zero discrepancies. This confirms those saved measurements, not completion of the experiment. See [current review notes](review_20261130/current/) and [the current validation receipt](../tools/finalization/validation_review_20261130.json). The earlier `COLAB_QUEUE_RECEIPT.json`, `validation_20261130.json` and bundled-tools hash above remain historical records and have not been overwritten.

A separate [16-model inference protocol](../studies/verifier_susceptibility_20261130/protocol.md) was committed as `a4ccbf6` before response collection. The amended eighty-question comparison is complete, with 1,280 main responses and 160 separately identified setting-diagnostic responses. See [the final paper scope](FINAL_PAPER_SCOPE_20261130.md). It evaluates verifier susceptibility on new responses without policy updates. It does not change this frozen study, establish persistence or recovery, or replace its missing primary endpoint.


