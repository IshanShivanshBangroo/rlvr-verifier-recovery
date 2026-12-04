# Fresh 1.5B source collection

This package creates three new source histories for the prospective exploratory model-scale study. It does not reuse a 0.5B checkpoint. The source histories are not the five-arm repair experiment and do not establish a cross-model effect.

The immutable model is `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, with initialization seeds `21173`, `21271`, and `21379`. Each history has five shared clean rounds, then sixty faulty rounds and a matched sixty-round clean continuation from the complete round-five state. This gives 375 sampled training rounds and 24,000 training responses. Full checkpoint state, including the data cursor and RNG, is restored at the fork.

Only the original private training pool of 512 addition questions and its development pool of 32 questions enter source generation. The legacy runner calls its monitoring field `test`; here that field contains only those 32 old development questions. Six branch/time checks per seed give exactly 576 greedy monitoring responses. The unchanged component-v2 holdout is read only for identity and overlap validation. No endpoint response is generated during source collection.

The qualified numerical core is copied without editing it. A small, hash-bound adapter supplies the frozen original training/development records instead of calling the core's question generator. This is an explicit change in data provision. The core's `development` classification is retained because these are exploratory source histories, with no claim that the original research eligibility gates apply to this new model.

## Required private inputs and preparation

Use a reviewed pinned checkout. All prepared inputs, qualifications, checkpoints, logs and backups must remain outside the source repository. The scripts do not upload an archive, create a public link, or download prepared data.

The following variables identify already-existing private inputs:

```bash
REPO=/content/rlvr-verifier-recovery-scale
SCALE_ROOT=/content/drive/MyDrive/RLVR_Verifier_Recovery/model_scale_replication_1p5b
ORIGINAL_RUN=/content/private_original/results/research_t4/20261130T053915Z-research-4cdace5f
QUALIFICATION="$SCALE_ROOT/qualification"
DESIGN="$SCALE_ROOT/design_v1"
PREPARED="$SCALE_ROOT/source_prepared_v1"
```

`ORIGINAL_RUN/splits.json` must have SHA-256 `f7fa024e7a6d5a8bf977fef1be5cdccd0545dd8f371ab71a7460653bb120174a`. The passed qualification must come from this study's separate 1.5B technical pilot, with the original private archive provenance, one real update from the first informative batch among at most four fixed development batches, exact full-state restoration, and the recorded package/CUDA/GPU environment. Failed qualification stops preparation. Its disposable checkpoints never initialize a source history.

First freeze the repair design. This freezes its question panel, five arms, schedules, analysis and code before any source scientific call. Its command belongs to the adjacent `repair/` package:

```bash
python "$REPO/studies/model_scale_replication_1p5b/repair/prepare_component_repair.py" design \
  --original-source-run "$ORIGINAL_RUN" \
  --reference-prepared "$REPO/studies/state_repair_extension_20261201/prepared_v2" \
  --core "$REPO" --out "$DESIGN"
```

Then prepare the source collection. The protocol argument is the parent study protocol, which must match the design's captured `source_bundle/study_protocol.md`:

```bash
python "$REPO/studies/model_scale_replication_1p5b/source_collection/source_collection.py" prepare \
  --splits "$ORIGINAL_RUN/splits.json" \
  --holdout "$REPO/studies/state_repair_extension_20261201/prepared_v2/holdout.json" \
  --qualification "$QUALIFICATION" \
  --protocol "$REPO/studies/model_scale_replication_1p5b/protocol.md" \
  --repair-design "$DESIGN" --out "$PREPARED"

python "$PREPARED/source_collection.py" check --prepared "$PREPARED"
```

The source freeze binds the completed qualification, exact source pool, immutable model, seeds, runtime, numerical core, supplied-data adapter, snapshot helper, auditor, launcher, parent protocol, and pre-source repair-design freeze. Existing freeze directories cannot be overwritten. These commands should run only after protocol review and a passed actual qualification. No actual study preparation or model execution is performed by importing this package or running its unit tests.

## Run, pause and resume

On the same qualified runtime, run the copied frozen launcher:

```bash
python "$PREPARED/launch_source.py" \
  --prepared "$PREPARED" \
  --work-root /content/rlvr_1p5b_source_work \
  --backup-root "$SCALE_ROOT/source_backups" \
  --max-hours 5.5 --backup-seconds 60
```

The generic core commits orchestration state every five rounds and at phase/branch boundaries. The launcher copies verified committed states to the private backup directory and publishes `LATEST.json` only after file hashes and destination read-back pass. It retains the last two verified committed backups. Complete final evidence and failed attempts remain separate. Local run and launcher locks prevent a second writer in the same work directory.

At the wall-time limit, the launcher interrupts the worker and preserves a verified committed backup. It reports `paused_at_walltime_with_committed_backup` with `promotable: false`. Such a run must not enter the repair preparation step. If no committed checkpoint exists, it reports failure rather than claiming a resumable pause. A failed run or audit also gets a private, hashed copy of stopped-run evidence and launcher logs, explicitly marked non-resumable. Such failure copies never replace `LATEST.json`.

Run the same command to continue an existing local committed run. If the local runtime was lost, use an empty working directory and add `--restore-latest`:

```bash
python "$PREPARED/launch_source.py" \
  --prepared "$PREPARED" \
  --work-root /content/rlvr_1p5b_source_work \
  --backup-root "$SCALE_ROOT/source_backups" \
  --max-hours 5.5 --backup-seconds 60 --restore-latest
```

Restore verifies every file and copies the committed state to a fresh working run. A mismatched preparation, corrupt backup, unsafe path, older local sequence, changed runtime or code, or an existing backup without explicit restore prevents a new run. A completed run can finish wrapper metadata and repeat the independent audit without model calls.

## Completion interface

Only `status: passed` from the launcher permits the next step. The private run directory has `config.json`, `splits.json`, `manifest.json`, and for each seed:

- `checkpoints/pre_fault.pt`, the complete round-five state;
- `checkpoints/clean/final.pt`, the matched clean round-65 state;
- `checkpoints/never_fixed/final.pt`, the faulty round-65 state;
- `checkpoints/faulty.pt`, the shared fault checkpoint and lineage evidence;
- raw responses, training metrics, monitoring records, checkpoint sidecars and branch lineage.

The independent auditor verifies all raw task identities, exact arithmetic scores and assigned rewards, unique response indices, update/cursor histories, branch/seed coverage, 375 actual rounds, 24,000 actual training responses, 576 actual dev-monitoring responses, model/runtime identity, and checkpoint file hashes. It does not deserialize checkpoint tensors; the repair loader independently validates the compact model identity during restoration.

`source_collection_audit.json` reports `error_count: 0` only on a complete audit and binds `prepared_freeze_sha256`, `qualification_receipt_sha256`, `repair_design_freeze_sha256`, `configuration_sha256`, `audit_script_sha256`, `core_source_hashes`, actual counts and a full run-file hash/byte inventory. `source_collection_evidence/` contains the frozen source identity, auditor, source wrapper, study protocol, qualification receipt and repair-design freeze. The repair preparer must validate these before binding all nine required source checkpoint identities. A pause or failed audit cannot be substituted for completion.

Independent audit can also be invoked directly without loading a model:

```bash
python "$PREPARED/audit_source.py" --prepared "$PREPARED" --run "$SOURCE_RUN"
```

CPU invariant checks:

```bash
python -m unittest discover \
  -s studies/model_scale_replication_1p5b/source_collection -p 'test_*.py' -v
```

These checks use temporary unit-test records and checkpoint byte strings to exercise refusal and restore paths. They are not qualification evidence, trained models, or scientific results.
