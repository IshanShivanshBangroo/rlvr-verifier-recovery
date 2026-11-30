# Reproducing the saved evidence

The commands below audit saved responses and states. They do not generate new model responses or run policy training. Run them from the project root, and write new analysis outside each original run directory.

## Restore the project and checkpoints

The source archive contains tracked source, raw evidence and `rlvr-verifier-recovery/REPOSITORY.git.bundle`. The companion archive contains checkpoint tensors under `rlvr-verifier-recovery/results/...`. Extract them separately to retain both package inventories:

```bash
unzip RLVR_Project_Source_and_Evidence.zip -d source_unpack
unzip RLVR_Project_Checkpoints.zip -d checkpoint_unpack
git clone source_unpack/rlvr-verifier-recovery/REPOSITORY.git.bundle reproduced-project
cp -a checkpoint_unpack/rlvr-verifier-recovery/results/. reproduced-project/results/
cd reproduced-project
```

Cloning the bundle restores tracked source, evidence and Git history. It does not restore the ignored checkpoint tensors; the copy step is required. Without Git, use the extracted source directory as the project and copy the same checkpoint `results/` contents into its `results/` directory. Preserve original relative paths. Missing `.pt` files cause the complete training-run audit to fail its checksum inventory check; do not remove those entries to make it pass.

## Environment and tests

The new local training runs used Python 3.12.14 and CPU PyTorch 2.5.1. The recorded CPU environment is in `requirements-cpu-tested.txt`; each run also records its own versions and hardware.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-cpu-tested.txt
python -m pip install --no-deps -e .
python -m pytest -q
```

Tests use controlled software fixtures. Their generated examples are not research observations. The archived October pilot ran on a T4; the later local integration, benchmark and development runs used CPU. Do not label the latter as GPU experiments. For new Colab execution, use the notebook's installation steps, which preserve its CUDA-enabled PyTorch. The CPU lock file is not a GPU environment recipe.

## Recompute existing analyses

Use a new output directory for each reproduction attempt. The historical pilot analyzer writes into its input copy, so first copy that run:

```bash
mkdir -p reproduced
cp -a results/midterm_20261023 reproduced/midterm
python scripts/audit_midterm.py --source reproduced/midterm
python results/midterm_20261023/analysis/analyze_pilot.py reproduced/midterm
python scripts/analyze_calibration.py --results results/development --out reproduced/calibration
python scripts/analyze_experiment.py --run results/integration/20261129T235503Z-integration-99b27109 --out reproduced/integration
python scripts/analyze_experiment.py --run results/benchmark/20261130T000950Z-benchmark-f9f8d1e4 --out reproduced/benchmark
python scripts/audit_scoring_independent.py \
  --run results/development/smollm2_135m_20261129 \
  --run results/development/qwen_05b_20261129 \
  --run results/development/qwen_05b_matched_20261130 \
  --run results/integration/20261129T235503Z-integration-99b27109 \
  --run results/benchmark/20261130T000950Z-benchmark-f9f8d1e4 \
  --out reproduced/independent_scoring
```

The midterm script regenerates its bootstrap and matched-random-assignment summaries from saved responses. The independent audit checks the original archive and its scores before that regeneration. Calibration analysis re-scores the saved development responses. Training analysis checks completion, raw scores, schedules, provenance hashes and checkpoint inventories, then produces tables and figures. Check each command's exit status and its saved audit JSON. Compare numerical tables and audit checks; PDF/PNG bytes can differ across plotting-library versions.

The separate v2 scoring audit imports no project evaluator. It uses independent lexical checks and exact rational arithmetic to verify parsed values, format rules, numerical correctness and false rewards. Parsed-value spelling is compared numerically. Saved truncation flags are checked against finish reasons and token caps where available; this does not independently rerun stopping or decode the token IDs.

## Main two-seed development comparison

The designated run is `results/development_training/20261130T002637Z-development-66b8131c`, with seeds `20261201` and `20261202`. Its name alone does not establish completion. Before analyzing it, check the actual manifest:

```bash
RUN=results/development_training/20261130T002637Z-development-66b8131c
python - "$RUN" <<'PY'
import json
import sys
from pathlib import Path
m = json.loads((Path(sys.argv[1]) / "manifest.json").read_text())
assert m["status"] == "completed", f"Run is {m['status']}; wait for completion."
assert set(m["completed_seeds"]) == {20261201, 20261202}
print("Both training seeds are complete; proceed to the independent audits.")
PY
```

Only after that check passes, and after restoring the companion checkpoints, run:

```bash
python scripts/analyze_experiment.py --run "$RUN" --out reproduced/development
python scripts/audit_scoring_independent.py --run "$RUN" --out reproduced/independent_development
python scripts/check_replay_equivalence.py --run-dir "$RUN" --seed 20261201 --output reproduced/replay_seed_20261201.json
python scripts/check_replay_equivalence.py --run-dir "$RUN" --seed 20261202 --output reproduced/replay_seed_20261202.json
```

The replay audits compare saved model, optimizer, scheduler, RNG and data-cursor state at matched clean-replay lengths. They do not rerun training or establish capability recovery. Their output paths must be new. Compact checkpoints contain adapters, buffers and training state, plus a pinned base identity/digest. State comparison does not download the base model; actually restoring a policy for further generation requires that exact base revision.

Checkpoint deserialization uses Python pickle through `torch.load(..., weights_only=False)`. Use only trusted local checkpoints from this project. A recorded hash checks identity, not whether an unknown third-party file is safe to load.

## Original sources and interrupted runs

| Recorded runner hash prefix | Preserved package | Associated run |
| --- | --- | --- |
| `f0089a4e49a6` | `provenance/source_snapshots/f0089a4e49a6/rlvr_recovery/` | Earlier integration and initial benchmark attempt |
| `0db41238a9fc` | `provenance/source_snapshots/0db41238a9fc/rlvr_recovery/` | Completed low-memory benchmark |
| `5dbf8b0475b0` | `provenance/source_snapshots/5dbf8b0475b0/rlvr_recovery/` | Main two-seed development run |

The full hashes in each manifest are authoritative. These snapshots explain earlier implementations without changing archived outputs. Current analysis scripts audit the saved records; resuming training instead requires the original package sources and exactly matching config, Python/package versions, CUDA device count and GPU model. Use the appropriate complete snapshot as the imported `rlvr_recovery` package if the working sources have changed. Do not assume that setting `PYTHONPATH` overrides a script that explicitly prepends another source directory.

For a run created with the current runner and unchanged working sources:

```bash
python scripts/run_experiment.py --resume PATH_TO_COMPLETE_INTERRUPTED_RUN_DIRECTORY
```

This command can perform new training; it is separate from the offline audits above. It requires `resume.json`, both committed logs and the referenced state files. Stop any old runtime before restarting on another host. Runs without an orchestration checkpoint cannot resume this way. The older `0db41238a9fc` runner predates portable checkpoint paths; keep its original location if resuming it. The current portable runner permits moving the complete directory while retaining its relative file layout and matching identities. A CPU run cannot be resumed on a GPU as an exact continuation. A completed run is returned unchanged.
