# T4 qualification execution

The connected Colab session was observed to have Python 3.13.16, PyTorch 2.14.1+cu130, CUDA available, and a Tesla T4 with 14.5631713867 GiB total memory. The commands below preserve that installed PyTorch build. The experiment records installed package versions, hardware and immutable model revision in its manifest.

The study uses FP32, the existing exact evaluator, LoRA rank 8, generation batch 4, update microbatch 1 and greedy evaluation batch 16. These settings are expected to fit this GPU; the actual update and restore check must succeed before launching the study. GPU responses need not be identical to CPU responses even with the same source and seeds. A separate fresh GPU development calibration is included.

## Install from the uploaded ZIP

Upload `rlvr_t4_qualification.zip` to `/content`. Then run:

```python
import zipfile, pathlib, os, hashlib
archive = pathlib.Path('/content/rlvr_t4_qualification.zip')
print('Uploaded ZIP SHA256:', hashlib.sha256(archive.read_bytes()).hexdigest())
target = pathlib.Path('/content/rlvr-verifier-recovery-t4')
assert not target.exists(), 'Use the existing directory when resuming; do not overwrite a run.'
with zipfile.ZipFile(archive) as z:
    z.extractall('/content')
os.chdir(target)
os.environ['PYTHONPATH'] = str(target / 'src')
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
```

```python
%pip install -q -e ".[test]"
```

```python
import json, hashlib, pathlib, importlib.metadata, torch
root = pathlib.Path.cwd()
package = json.loads((root / 'PACKAGE_MANIFEST.json').read_text())
for name, expected in package['files'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
print('Source/config/data package hashes verified')
print({p: importlib.metadata.version(p) for p in ['torch','transformers','accelerate','peft','huggingface-hub','numpy','scipy']})
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).total_memory / 2**30)
```

```python
!python -m pytest -q
```

## Fresh calibration and real GPU update

```python
!python scripts/qualify_next_study.py --device cuda --seed 915031 --data-seed 884031 --out results/qualification/qwen05b_gpu_fresh_64x8_cap32 --prior-results data/qualification_prior
!python scripts/audit_qualification.py results/qualification/qwen05b_gpu_fresh_64x8_cap32 --out results/qualification/qwen05b_gpu_fresh_64x8_cap32_audit.json
!python scripts/check_gpu_feasibility.py --tasks results/qualification/qwen05b_gpu_fresh_64x8_cap32/tasks.json --out results/qualification/t4_actual_update_check
```

```python
import json, pathlib
cal = json.loads(pathlib.Path('results/qualification/qwen05b_gpu_fresh_64x8_cap32/manifest.json').read_text())
audit = json.loads(pathlib.Path('results/qualification/qwen05b_gpu_fresh_64x8_cap32_audit.json').read_text())
gpu = json.loads(pathlib.Path('results/qualification/t4_actual_update_check/manifest.json').read_text())
assert cal['status'] == 'completed' and audit['passed']
assert cal['summary']['format_ok'] / cal['summary']['responses'] >= .95, 'Observed format gate failed; retain the run and review before training.'
assert gpu['status'] == 'completed' and gpu['checkpoint_restore_exact']
assert gpu['update']['optimizer_updated']
print('GPU feasibility passed:', gpu['peak_allocated_bytes'] / 2**30, 'GiB allocated peak')
print('GPU calibration:', cal['summary'])
```

## Fixed two-seed qualification

Run only after the preceding checks pass:

```python
!python scripts/run_experiment.py --config configs/qualification_qwen05b_p8_g8_t4.json --output results/qualification_training_t4
```

The fixed run has five clean-prefix rounds and 30 faulty-window rounds, with clean, systematic and random conditions; it has no recovery phase. It uses independent competence screening and 256 held-out questions per task. Its output directory is printed as `RUN_DIR=...`. A run is complete only when the manifest reports both seeds completed and `status: completed`. A live cell or partial results file is not a completed result.

## Resume and export

Resume the exact directory printed by the original run, with the same source, config, package versions and GPU type:

```python
!python scripts/run_experiment.py --resume results/qualification_training_t4/REPLACE_WITH_ORIGINAL_RUN_DIRECTORY
```

The runner commits orchestration state every five rollout rounds and at phase boundaries. It preserves adapter tensors, optimizer, scheduler, RNG and data cursor. On interruption it can discard the uncommitted suffix and replay from the committed checkpoint. Do not delete an interrupted directory or rerun from the beginning under the same name. Colab VM deletion also deletes `/content`; saving the result directory externally is needed to survive that event. CUDA checkpoints require a CUDA runtime for exact RNG restoration and the runner rejects environment/source mismatches.

After completion, download all generated results, including compact checkpoint `.pt` files:

```python
import shutil
from google.colab import files
shutil.make_archive('/content/rlvr_t4_qualification_results', 'zip', root_dir='results')
files.download('/content/rlvr_t4_qualification_results.zip')
```

The GPU check's one development update is discarded before the qualification. Each training seed loads a fresh pinned base model. The study's conclusions require the independent score/provenance and qualification-gate analyses after all branches complete.
