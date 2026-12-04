# Completed T4 recovery study

Run `20261130T053915Z-research-4cdace5f` is completed and audited. All fifteen branches for seeds 1173, 1271 and 1379 are retained. **Do not resume training.** The current integrated report is [the main manuscript](../paper/RLVR_Verifier_Study.md); the dated reporting record is [final delivery](FINAL_DELIVERY_20261201.md). Course presentation materials are preserved privately.

The directly retrieved original `research_completion.json` reports `completed_and_audited`, training exit zero, completed manifest, and both frozen analyses with exit zero. The finalization receipt reports `completed`, unchanged inputs, verified Drive readback and all five stages with exit zero. See [completed evidence](COMPLETED_T4_RESEARCH_20261201.md) and [the detailed local review receipt](../results/completed_t4_research/detailed_review_receipt.json). All three `random_assignment_replay.status` values are explicitly `passed`, thirty batches each, in the original matching Python runtime. A version-mismatch skip is not counted as a pass.

## Frozen design and result

Qwen2.5-0.5B-Instruct revision `7ae557604adf67be50417f59c2c2f167def9a775`, FP32 rank-eight LoRA, one Tesla T4, fixed seeds 1173/1271/1379, five clean-prefix rounds, thirty fault rounds and thirty post-discovery rounds. All five conditions and 2,048 addition plus 2,048 subtraction questions are present. Protocol SHA-256 `f3b5f07f6e548e3660b8a1441f508a1e5a106ee131e920b0ae189a96e585c6ee` is unchanged.

Final addition accuracy averaged 91.455078125% for rollback and 91.30859375% for continuation. The difference is +0.146484375 percentage points, with 95% joint-question bootstrap interval [-0.455729167, 0.748697917] and Hoeffding sensitivity interval [-5.855533071, 6.148501821]. The bootstrap resamples 2,048 question units with all seed outcomes kept together, using 19,999 PCG64 draws and seed 87103265. It conditions on these three trained policy pairs; no training-seed population claim or equivalence is established.

Clean-minus-faulty discovery gaps are 2.197265625, 1.171875 and 1.708984375 percentage points. Each fails the required deficit above five points. Recovery time is **NOT ASSESSED**, with no onset or confirmation time assigned. The three-check one-sided operational criterion remains unchanged. The fixed-budget endpoint still has a valid interpretation as an unresolved comparison of complete strategies.

## Preserved evidence and operational history

The [private notebook](https://colab.research.google.com/drive/18JSgYRQAk-UQUonPLLfn4fgt440Pejb3) and [private Drive project](https://drive.google.com/drive/u/0/folders/1y5b46okxd4E_n5BjxfP80ynhOchUZCy3) retain source, checkpoint backups, logs and complete exports. Raw archive SHA-256 is `482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807` (468,397,961 bytes); analysis archive SHA-256 is `7899ee8d0ec7beff0415cc472ce133952ec7b5481db9d4b0a8e5e2dcd752f759` (1,890,616 bytes). All 185 raw checksum entries and 62 analysis entries were verified. Large tensors remain outside Git.

The [30 November active record](history/ACTIVE_T4_STUDY_20261130.md) preserves the dated process, backup, package, pre-launch replay and pending-cell observations. The [paid continuation record](PAID_T4_RESUME_20261130.md) and [attachment alignment](FINALIZATION_ALIGNMENT_20261130.md) remain historical records. Earlier queued bundles are not current execution instructions.

The completion review around 05:00 Eastern found no active Colab sessions; reconnect was allocating. No GPU was allocated or model generation requested for final manuscript integration. No further purchase, sharing change or new experiment was made.

The separate sixteen-implementation inference study has 1,280 main responses and 160 diagnostic responses. It is not sixteen trained recovery models and retains its resource amendment, provider-setting limitations and original results.

## Expanded final reporting package

The [current final-results record](FINAL_RESULTS_20261201.md) and [expanded paper delivery](FINAL_DELIVERY_20261201.md) add the complete analysis package and separately labeled fifteen-rule saved-output sensitivity. The earlier independent raw-evidence audit remains preserved. The completed presentation is retained privately. No new training or model generation is needed for this reporting update.
