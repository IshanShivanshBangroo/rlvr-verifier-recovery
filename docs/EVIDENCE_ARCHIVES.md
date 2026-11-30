# Evidence archives and repository scope

The GitHub repository contains source, protocols, tests, readable analyses, exact figure tables, selected figures and provenance receipts. Large raw T4 response files, checkpoint tensors and repeated frozen evidence trees are retained in the complete archives below. The small real-replay response files remain in Git so that the replay receipt can be inspected alongside them.

A clone of the repository alone is not the complete training-evidence bundle. Restore the applicable archive before running an audit that needs every raw response or checkpoint byte. The recorded hashes, run identifiers and checkpoint indexes in Git allow comparison with those original files. Existing historical records are retained; this selection does not delete or replace earlier evidence.

## Verified archive identities

The following sizes and SHA-256 values were computed directly from the recovered archive bytes on 30 November 2026. They identify existing artifacts, not newly executed experiments.

| Archive | Exact bytes | Purpose |
|---|---:|---|
| `rlvr_t4_followup_code.zip` | 268516 | Original frozen follow-up source package used for the ongoing research run. |
| `rlvr_t4_qualification_verified.zip` | 68068902 | Complete two-seed T4 qualification records and model states, including restored/finalized inventory. |
| `rlvr_t4_recovery_prelaunch.zip` | 9216140 | Guarded research preparation, fixed splits, bound evidence, runtime planning and real replay audit. |
| `20261130T073946240824Z.zip` | 96897164 | Verified committed snapshot of research run `20261130T053915Z-research-4cdace5f`. This is a partial snapshot, not a completed study. |
| `RLVR_Project_Source_and_Evidence_v2.zip` | 5485872 | Earlier project source and evidence, including development results. |
| `RLVR_Project_Checkpoints.zip` | 304658695 | Separate earlier CPU/model-state companion archive. |

```text
a1b9d065be2b18c98c7a6a9b1f54eda89d95ab702da6f8e78989b2ee5dd80211  rlvr_t4_followup_code.zip
fb9f9678e09f85e00a4236a1a4c932501c462c95369c9510585e7b6e1c4a3261  rlvr_t4_qualification_verified.zip
d78eb07ec4a6230468d51ad5b9fa5b4929b31d1cb5a406f0e4bad99612942ca6  rlvr_t4_recovery_prelaunch.zip
de84134b8818ef844b7acf3bd9cd8d00cb9e72525c3d1d3023b471a708b95c41  20261130T073946240824Z.zip
c39d59c5b2874bfa634786f7931490688a88d0dfbc17533f0c8782b760f45352  RLVR_Project_Source_and_Evidence_v2.zip
107d1d91f230bf93125f473f454d68d88c90f44da000602ce17b9256925defb7  RLVR_Project_Checkpoints.zip
```

The four T4 archives are preserved inside `RLVR_Continuation_Package_2026-11-30.zip`, in its `archives/` directory. The earlier source and checkpoint archives are separate companion files. The [private study evidence folder](https://drive.google.com/drive/u/0/folders/1y5b46okxd4E_n5BjxfP80ynhOchUZCy3) holds the study's source packages, committed backups and export location. Access to the repository does not automatically grant access to that folder. The [active-study record](ACTIVE_T4_STUDY.md) identifies the notebook and the continuation precautions.

Later backup or completion filenames must be taken from a verified receipt. Do not substitute a newer-looking filename without checking its manifest and every recorded hash. The snapshot listed here remains partial even if a later runtime observation has advanced beyond it.

## Reproduction and continuation

Use the frozen code, exact preparation and matching evidence for the run being audited. The current completion supplement under [tools/finalization](../tools/finalization/) is separate from that frozen scientific source. It adds independent checks after the frozen primary analysis; it does not revise training, replace missing records or infer a result from partial evidence.

For qualification reproduction, restore the complete qualification and prelaunch archives, preserve their paths, and use the original code package and its recorded dependencies. For continuation, first establish that no writer is active and then use a verified committed snapshot with the unchanged code and configuration. A snapshot requires `SNAPSHOT_COMPLETE.json` with status `verified_committed_snapshot` and matching file hashes. Do not run a second writer against an active run.

Successful hash verification establishes consistency of the retained bytes. It is not external attestation of model generation, publication readiness or scientific validity. The complete record audits, independent scoring and methodological interpretation remain necessary.
