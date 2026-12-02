# Prospective state repair extension, version 2

This separate experiment tests a known Adam-reset intervention after verifier correction. It reuses three source histories and reports conditional question uncertainty. Read `protocol.md` before execution. The existing completed studies and course poster are not changed.

The five arms retain or reset the optimizer on faulty round-65 and clean round-65 policies, plus a round-5 weight rewind with a fresh optimizer. They share 240 training prompts in a newly frozen order and separate paired generation/update RNG schedules. Every arm runs 30 new rounds. New evaluation uses 512 addition and 512 subtraction questions; all 10,799 recorded prior operand pairs are excluded.

## Colab launch

Unzip the uploaded bundle into `/content/state_repair_bundle_v2`. The bundle contains `prepared/` with all frozen inputs and source, but no model weights. Supply the original completed 468,397,961-byte archive already on Drive. The launcher verifies its SHA-256, extracts only the twelve required original inputs (nine checkpoints and three metadata files), and verifies each file. The exact archive filename is not significant; its required hash is `482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807`.

Use a local work directory and a new dedicated Drive backup directory. Replace the two Drive paths below with the existing original archive and a new study backup folder.

```python
import subprocess, sys
prepared = '/content/state_repair_bundle_v2/prepared'
source_archive = '/content/drive/MyDrive/PROJECT/ORIGINAL_COMPLETED_ARCHIVE.zip'
work = '/content/state_repair_execution_v2'
backup = '/content/drive/MyDrive/PROJECT/state_repair_extension_20261201_v2'
common = ['--prepared', prepared, '--source-archive', source_archive,
          '--work-root', work, '--backup-root', backup]
launcher = prepared + '/source_bundle/launch_colab.py'
subprocess.run([sys.executable, launcher, 'qualify', *common], check=True)
```

Qualification makes no calls on new held-out questions. It checks all source compositions, greedy evaluation on 32 old development questions at batch 16 and four repetitions of them at batch 128, with exact response equivalence checks, one actual disposable training update on eight old development prompts, and exact post-update checkpoint restoration. If the fixed qualification round has no nonzero advantages, qualification fails visibly and does not choose alternative prompts. Inspect the runtime and timing receipt before launching the full run.

```python
subprocess.run([sys.executable, launcher, 'run', *common, '--max-hours', '6'], check=True)
```

The run uses the unchanged original numerical scorer, model loader, rollout generator, loss, and optimizer-update implementation. Adam state is retained or reset explicitly; the learning-rate scheduler is newly constant in every arm. GPU qualification checks compatibility rather than silently relaxing it. The core loader requires one T4, the pinned model revision, FP32 and the original LoRA identity.

Local logs are committed with checkpoints every five rounds. Every commit produces an atomic Drive ZIP with SHA-256 readback and a `LATEST.json` receipt; the two newest snapshots are kept. Never point the backup argument at an unrelated existing directory. To recover after runtime loss, verify the latest snapshot against `LATEST.json`, extract it into the same local `work/run` path, restore the qualification directory from its separate backup, and rerun the same command. Original inputs and frozen preparation remain immutable.

If interruption occurs before the initial resume record is created, preserve that failed attempt directory and use a new local work directory. Do not overwrite failed qualification records or change the frozen design based on results. Wall-time interruption pauses the full schedule; it does not select completed arms as the final result.

On completion the launcher independently audits all 46,080 evaluation records, 28,800 training responses and 450 round records. Only a passing audit permits analysis. Analysis exports primary and secondary contrasts, per-history results, accuracy counts and verification receipts; a final persistent snapshot includes them. Conditional bootstrap intervals must be reported alongside the wider Hoeffding sensitivity intervals. This design is not a new-history replication or a general publication-readiness guarantee.

## Local preparation and checks

`prepare_component_repair.py --source-run ORIGINAL_EXTRACT --late-run COMPLETED_LATE_RUN --core ORIGINAL_CORE --out NEW_PREPARED_DIRECTORY` creates and hashes all prospective inputs without importing model libraries. Source code must be complete before freezing. Do not edit a prepared source bundle; any revision requires a new freeze and a documented reason before fresh evaluation.

`python -m unittest discover -s . -p 'test_component*.py' -v` runs software checks only. These fixtures are not experimental results. The actual model update and restoration gate is performed separately in Colab.

## Compute-only amendment

Version 1 qualification passed with32 old-development greedy responses,64 sampled training responses and1 discarded optimizer update; no fresh-held-out responses were generated. Its timing projected about4.9 hours before margin. Version 2 changes only evaluation batching to128 and its technical qualification. Questions, schedules, seeds, arms, training settings, endpoints and analysis remain fixed. Qualification checks128 repeated-old-question responses against their batch 16 baseline and fails on any mismatch or OOM, without fallback. This finite check is not a universal batch-invariance proof. Version 1 remains preserved.
