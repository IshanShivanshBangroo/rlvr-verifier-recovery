# Paid T4 continuation, 30 November 2026

## Verified status

The user purchased the one-time 100-compute-unit pack. The signed-in Colab account displayed 100 units before allocation. A fresh Tesla T4 runtime connected, with one active session and no existing research trainer in the process inventory. Colab displayed an approximate consumption rate of 1.24 units per hour. This is an observed rate, not a guaranteed future rate.

The same frozen run resumed at 20:44 Eastern on 30 November (2026-12-01T01:44:13Z). Process 3322 used the original entry point:

```text
/usr/bin/python3 /content/rlvr-recovery-followup/results/prepared_t4_recovery/frozen/scripts/run_experiment.py --resume /content/rlvr-recovery-followup/results/research_t4/20261130T053915Z-research-4cdace5f --confirmatory
```

This is a continuation of the original experiment, not a new run or an additional seed. The source, protocol, configuration, model revision, data and scientific endpoints remain unchanged. The resume history records 2026-12-01T01:44:24.531913Z.

## Restored evidence and environment

The restored snapshot was `20261130T073946240824Z.zip`, sequence 40, 96,897,164 bytes, SHA-256 `de84134b8818ef844b7acf3bd9cd8d00cb9e72525c3d1d3023b471a708b95c41`. All 44 receipt-listed files passed size and SHA-256 checks before launch. Original archives remain on Drive; restoration used the fresh runtime filesystem.

| Component | Verified value |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 |
| Hugging Face model library | 4.57.1 |
| PEFT | 0.17.1 |
| NumPy | 2.4.6 |
| Hugging Face Hub | 0.36.0 |
| GPU | One Tesla T4 |
| Protocol SHA-256 | `f3b5f07f6e548e3660b8a1441f508a1e5a106ee131e920b0ae189a96e585c6ee` |

The fresh runtime initially had newer model-library packages. They were restored to the recorded versions, then checked in a separate process. The frozen runner independently enforces its own resume guards. Shared source/evidence archive members were accepted only when byte-identical; an initial no-overwrite extraction guard stopped on an existing license file before the remaining restoration continued with an explicit equality check.

## New progress, not a completed endpoint

Fresh monitor output advanced from committed sequence 40 to sequence 46. The seed-1173 rollback branch then generated round 65. At 21:06 Eastern, a further committed snapshot was copied to Drive and verified:

| Field | Value |
|---|---|
| Archive | `20261201T020627029510Z.zip` |
| Bytes | 110,160,000 |
| SHA-256 | `845ec56612db6b71f6e68aaf43e9570ef4cf6860e0d099ce653704c6ec340c9b` |
| Captured sequence | 47 |
| Captured stage | Seed index 0, branch index 3, next round 30 |
| Drive readback | Verified |

A later manifest read in that same observation reported four completed branches and no completed seeds. This is distinct from the state captured atomically in snapshot 47. The full three-seed, fifteen-branch endpoint remains incomplete at this dated observation.

The monitor retains the original approximately hourly backup schedule, plus seed-completion and exit backups. The additional manual snapshot above has its own receipt in the resume-attempt folder; it is not added to the in-memory backup worker's event list.

## Completion checks configured

The resumed monitor runs the original trajectory/inventory and frozen primary analyses only after successful training. It then writes a complete raw-evidence archive and verifies the Drive copy. A separate finalization cell is visibly queued after that monitor. Queue status does not establish completion.

The reviewed reporting supplement preserves the ten repository files at commit `3f71508f83a7de290ce1d7c96a8a5411fd96b7bc`, unchanged by later documentation commit `7b906db`. Its flat ZIP is `rlvr_finalization_reviewed_20261201_3f71508.zip`, 45,995 bytes, SHA-256 `5b6ebb9da87b27b4efb6d1125db3d54ef0f346e43f6dfc66c7711dfe9f8c4b0a`. Every bundled member was verified after upload, and the Drive copy was read back successfully.

All 29 existing reporting/audit/orchestration tests passed in the matching Colab environment in 6.172 seconds. ReportLab 4.4.9 was installed without dependencies for PDF output; the tracked scientific package versions were checked unchanged. These software tests use constructed fixtures and are not experimental observations.

The queued pipeline requires all three seeds and fifteen branches, successful frozen analyses, exact saved-state replay, supplemental scoring/cohort/random-control checks, immutable-input checks and verified raw-evidence delivery. It then generates the completed-run report, tables, figures and a separate verified analysis archive.

## Durable continuation records

Private Drive project: `RLVR_Verifier_Recovery`.

- Attempt folder: `resume_attempts/20261201T014413Z/`
- Launch receipt: `launch_receipt.json`
- Runtime and test checks: `runtime_validation.json`, `reporting_tests.log`
- Additional checkpoint receipt: `manual_progress_backup.json`
- Operational code and queue receipt: `monitor_resume.py`, `finalize_after_monitor.py`, `operational_queue_receipt.json`
- Active monitor cell: `b53SYeHqSEH4`
- Queued reporting cell: `9YreZneXWRQF`
- Finalization source: `/content/rlvr-finalization-tools-20261201`
- Expected new output: `/content/rlvr-finalization-output-20261201`

Operational code hashes recorded on Drive are `4c6b30bdf4035acfdf39637fe26a78724a0fda40a44acbd964e4c17981c63528` for the monitor and `52a3dbd249985c93d20c9536ea2984e2e91ce347959c35b4dc42fd3eb1149fd2` for the queued finalization cell.

After completion, inspect `research_completion.json` and `finalization_completion.json`, verify the archives, inspect the figures and integrate the actual endpoint into the paper. Recovery time remains **not assessed** because the first seed failed its frozen discovery gate. All seeds, null findings and negative findings must remain in the report.
