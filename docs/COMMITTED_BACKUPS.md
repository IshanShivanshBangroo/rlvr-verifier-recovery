# Back up an active run without interrupting training

`scripts/snapshot_committed_run.py` uses only Python's standard library. It reads an atomic `resume.json` descriptor, copies the referenced checkpoints against their hashes, and copies exactly the committed byte prefix of each append log. It reconstructs JSON sidecars and the manifest from the captured descriptor. It neither acquires the trainer's writer lock nor loads a model.

```bash
python scripts/snapshot_committed_run.py \
  --run PATH_TO_ACTIVE_RUN \
  --out PATH_TO_NEW_BACKUP_DIRECTORY
```

For a mounted Google Drive, use a new timestamp-named destination under `/content/drive/MyDrive/`. The helper refuses an existing destination or a destination inside the live run. Keep the original source package separately; the backup's source hashes require that same code and compatible runtime when resuming.

Accept a backup only when `SNAPSHOT_COMPLETE.json` exists and its status is `verified_committed_snapshot`. The receipt records the captured sequence, progress and every copied file's size and hash. A later live sequence is normal: the snapshot contains the earlier committed state, with every referenced file checked independently. The helper performs destination read-back checks.

Failure preserves the partial destination and `SNAPSHOT_FAILED.json` when the filesystem permits it. An executable `resume.json` is removed from the failed snapshot's namespace and retained as `resume.unverified.json`. Retry into a new destination; do not overwrite the failed attempt or an earlier valid backup.

To recover, copy a verified backup into a fresh local working directory and run the original `scripts/run_experiment.py --resume PATH_TO_LOCAL_COPY` with the original package versions and GPU type. Preserve the backup. The runner checks its own descriptor, checkpoint and log hashes again before restoration.

This is a committed-state backup, not a complete archive of a live run. It excludes uncommitted output and earlier interrupted-attempt archives. Preserve the complete original result directory when execution finishes. A successful copy verifies file contents as read through the mounted filesystem; it cannot guarantee the remote provider's future availability.

The helper has 18 tests covering prefix integrity, atomic checkpoint replacement, descriptor advancement, changing live sidecars, unsafe paths, duplicate destinations and late copy failures. The fixtures contain test bytes, not experimental model checkpoints or responses.
