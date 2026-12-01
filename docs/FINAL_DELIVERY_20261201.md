# Completed study and final artifacts

The authorized frozen study and integrated reporting are complete. Run `20261130T053915Z-research-4cdace5f` retains all three seeds and fifteen branches. No training, model generation, threshold change or new purchase was performed during final integration. The repository remains private, and reporting changes belong only on `review/completed-t4-20261201`. Main remains unchanged at `37a9693a73f9f44037de334c84af69913f5f472e`.

## Delivered artifacts

| Artifact | Content and identity |
|---|---|
| [Main manuscript source](../paper/RLVR_Verifier_Study.md) | Integrated development, frozen research and inference results; 25 rendered pages and six figures. Prior source preserved in `paper/history/`. |
| [Paper PDF](https://chatgpt.com/library?file_id=libfile_fde3_f-dd4ee60195d8819194dbbd07ed496e8b_c8a934a95270819192e7e78c42524c08&account_id=personal) | `RLVR_Verifier_Study_2026-12-01(1).pdf`, saved readback 1,354,345 bytes, SHA-256 `bb5ce3fd5b31c12d1da755f856721f91e7ae28d7de9b545d18e0440d946b6e29`. |
| [Editable presentation](https://chatgpt.com/space/page_2290413e1ff481919db0c9a985d7a0d2) | Seventeen slides with native text/tables, a saved-evidence trajectory plot and speaker notes. [Source and reproduction notes](../presentation/README.md). |
| [Presentation PDF](https://chatgpt.com/library?file_id=libfile_fde3_f-840b4603ab148191b0c62e034bf15d8a_c8a934a95270819192e7e78c42524c08&account_id=personal) | `RLVR_Final_Presentation_2026-12-01.pdf`, saved readback 1,365,912 bytes, SHA-256 `7119856066f32931d47ef2e7806d09cc9e64d5b9be2bea01eafae752081a47c8`. Static rendering of the editable presentation. |

The saved PDFs include an appended container update. Their original local PDF bytes remain an exact prefix, and all 42 saved pages have identical extracted text and rendered pixels to the reviewed originals. Both original and saved byte identities, versions and file IDs are recorded in [delivery readback verification](../results/completed_t4_research/delivery_readback_verification.json) and [save receipts](../results/completed_t4_research/delivery_saved_files.json). Original paper PDF SHA-256 is `5565cb6754b017a96adf735d99267ac8286b0aa1370dde0e8ef325fa2ad78792`; original presentation PDF SHA-256 is `f59792d4b233789ac81aa8f5ecf6a28b7a4906d6edfe76b405976f2ec0e2f049`.

## Findings and scope

Rollback minus continuation is +0.146484375 percentage points, with 95% joint-question bootstrap interval [-0.455729167, 0.748697917] and Hoeffding sensitivity interval [-5.855533071, 6.148501821]. This resolves neither an advantage nor equivalence. The bootstrap uses 2,048 independent question units, with all three fixed seed-policy outcomes retained jointly, 19,999 PCG64 draws and seed 87103265. All three discovery gaps fail the required deficit above five points. Recovery time is **NOT ASSESSED**.

The manuscript and presentation retain the separate sixteen-implementation inference study of 1,280 main responses and 160 setting-diagnostic responses. Its resource amendment, provider defaults, output-budget limits, post-hoc parser sensitivity and all original outcomes remain visible. These are not sixteen trained recovery models. Inference Methods 3.4–3.5 and Results 4.4–4.6 are byte-identical to the prior manuscript sections.

The [final scope](FINAL_PAPER_SCOPE_20261201.md) maps the proposal and later midterm to the implemented design. Correct-sample/KL predictors, the repair-time sweep, prefix probe, second fault family and trained second-model replication remain deferred. No general rollback recommendation, grade or publication guarantee follows from the results.

## Verification completed

- Direct original monitor receipt reports `completed_and_audited`, training exit zero, all three completed seeds and both frozen analyzers with exit zero. The manifest and inventory establish fifteen branches.
- Original finalization reports `completed`, immutable inputs unchanged, Drive readback verified and all five stages with exit zero at 08:35 UTC.
- Raw archive of 468,397,961 bytes and analysis archive of 1,890,616 bytes passed archive checks, all 185 raw checksum entries and all 62 analysis-manifest entries.
- Independent Decimal rescoring reproduced all 390,693 evaluation responses. A separate 19,999-draw bootstrap reproduced the frozen primary interval exactly.
- All 24 original inventory checks passed, without skipped comparisons. Before/after input inventories are equal.
- Every seed has matching-runtime `random_assignment_replay.status == passed`, thirty random batches each. No version-mismatch skip was accepted.
- Original exact clean-35/rollback-65 checkpoint receipts were bound to raw hashes. All scientific state fields match. Local independent checks also reproduce screened-cohort identities and compare 4,096 equal saved prediction pairs and 1,920 equal saved rollout pairs per seed. These checks do not claim a new generation rerun.
- All 25 integrated manuscript pages, all 17 presentation slides, and the separate six-page completed-run supplement were visually inspected. Reporting checks retain original inference sections and exact numeric tables.
- Both final PDFs were saved persistently and read back with equal page text and pixels. The editable presentation was inspected at committed sequence 2.

Evidence and source are under [results/completed_t4_research](../results/completed_t4_research/). Full raw records, tensors, historical interrupted attempts and original frozen source remain in the authorized private Drive project. The compact inventory receipt identifies omitted large diagnostic arrays and the original complete audit hash; it does not replace the original audit.

The completion review around 05:00 Eastern found no active Colab sessions, with a later connection attempt still allocating. Final reporting used downloaded evidence and did not request or allocate a GPU. No runtime was terminated as part of this reporting work. A fresh check around 05:50 Eastern again showed “No active sessions.” The earlier failed allocation prompt was cancelled without requesting a runtime or executing any cell. The completion automation is now paused. [The closing receipt](../results/completed_t4_research/final_delivery_closeout.json) records all 54 reporting-file readback matches, the checked branch lease and the paused automation. This is not authorization for another experiment.
