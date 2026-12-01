# Completed frozen T4 run, 1 December 2026

Run `20261130T053915Z-research-4cdace5f` completed all fifteen branches for seeds 1173, 1271 and 1379. The saved finalization receipt reports completion at 03:35 Eastern on 1 December, unchanged scientific inputs, zero new model calls and verified Drive readback. Do not resume or retrain this completed run.

The raw archive was independently downloaded and verified at 468,397,961 bytes, SHA-256 `482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807`. The separate analysis archive was independently verified at 1,890,616 bytes, SHA-256 `7899ee8d0ec7beff0415cc472ce133952ec7b5481db9d4b0a8e5e2dcd752f759`. Both remain in the authorized private Drive project. All 185 raw checksum entries and all 62 analysis-manifest entries matched. ZIP integrity checks passed.

An additional independent Decimal scoring check reproduced strict correctness for all 390,693 research evaluation responses with no discrepancies. The separately implemented 19,999-draw PCG64 bootstrap with seed 87103265 reproduced the primary interval using 2,048 joint question units. Source, exact endpoint tables and verification receipt are under `results/completed_t4_research/`.

Rollback averaged 91.455078125% and continuation 91.30859375%. Their difference was +0.146484375 percentage points, with 95% conditional question-bootstrap interval [-0.455729167, 0.748697917] and Hoeffding sensitivity interval [-5.855533071, 6.148501821]. The interval includes zero; no advantage or equivalence is established. Seed-specific differences are -0.29296875, +0.390625 and +0.341796875 points. All three Holm-adjusted p-values are 1.

All three seeds failed the discovery deficit above five points. Recovery time remains NOT ASSESSED. No seed or observation was removed. The matching-runtime supplement explicitly records `random_assignment_replay.status == passed` for every seed, with thirty reconstructed random batches each. Its scientific checkpoint fields all match, alongside the three original exact clean35/rollback65 replay receipts.

## Remaining final delivery work

This record is not final manuscript or presentation delivery. The existing main paper `paper/RLVR_Verifier_Study.md` still needs the integrated completed results, amended abstract/RQ3/discussion/conclusion and explicit accounting of deferred predictor, repair-time sweep and prefix-probe aims. The sixteen-implementation inference study and its resource and provider-setting limitations must remain separate. The completed-run report is a separate generated document, not that integration. Inspect plots and every rendered final PDF page, update the presentation, persist final artifacts and update current README/scope summaries before declaring completion or pausing the completion task.

At this check the Colab page reported a disconnected runtime, and Manage sessions showed no active sessions. Reconnection remained at allocating runtime. Retained notebook output was not used as live training evidence. All completion claims above use downloaded Drive evidence. No training or finalization was rerun, no source or threshold was changed, and no additional purchase was made.
