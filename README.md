# Capability Regression under Systematic Verifier Errors in RLVR

## Spread, Persistence and Recovery

This project asks whether correcting a faulty numerical verifier is enough to restore performance, or whether restoring the last clean training state is more effective. The primary comparison is repair and continue versus full-state rollback. Performance on a neighboring arithmetic task measures possible spread.

**T4 qualification in progress:** the stronger two-seed study is running with eight questions and eight responses per round, a fixed 30-round fault window, independent competence screening, and 256 held-out questions per task. Fresh GPU calibration saved 512 real responses: 463 strictly correct, 509 satisfying the format rule, and 17 false rewards. Independent rescoring passed both in Colab and after download. A real LoRA update and checkpoint restore check used 2.08 GiB peak allocated GPU memory. These calibration and integration results do not establish a training deficit. The complete training comparison and its declared gates must finish before a recovery claim. See the [qualification protocol](docs/NEXT_STUDY_DESIGN.md), [frozen T4 execution notes](docs/COLAB_QUALIFICATION.md), and [post-run audit procedure](docs/POST_T4_AUDIT.md).

**Current status:** the implementation and complete two-seed, five-branch Qwen development comparison have finished. The comparison executed 196 rollout rounds and 108 optimizer updates, saving 1,568 training responses and 2,944 evaluation responses. All 24 record-audit checks pass, a second independent scorer finds no discrepancies, and all ten final checkpoints pass provenance checks. The results demonstrate actual verifier exposure and working full-state rollback. They do not establish a reproducible target-task deficit or a recovery advantage. The larger confirmatory study remains unrun. See [the measured results](docs/RESULTS.md).

### What is implemented

- Exact numerical checking, a systematic false-positive rule, and a within-batch count-matched random control.
- Pinned public models with LoRA adaptation and one fresh group-relative policy update per informative rollout batch.
- Clean, never-fixed, repair-and-continue, rollback, and random-control branches.
- Disjoint arithmetic problem pairs, separate development and test data, and an optional pre-training reliability screen.
- Checkpoints containing adaptation weights, optimizer, scheduler, random state and data cursor, with verification of the frozen base model.
- Raw generation records, actual optimizer-update counts, runtime measurements, checksums and checkpoint lineage.
- Independent rescoring, paired problem-level bootstrap intervals, and figures generated from saved records.

The main record audit recomputes scores using the project evaluator. A second audit, `scripts/audit_scoring_independent.py`, uses separate parsing logic and exact rational arithmetic without importing that evaluator. It checks all 5,888 saved records across the completed new runs, including all 4,512 records in the two-seed comparison, with zero discrepancies. The historical pilot has its own separately implemented audit.

The software tests use small constructed fixtures to check implementation behavior. Those fixtures are not research results. The experiment results use actual pretrained models.

### Evidence and interpretation

| Artifact | What it establishes |
| --- | --- |
| `results/midterm_20261023/` | Historical inference on 1,024 saved responses, reward-placement comparisons, and a reproducible audit. There were no policy updates. |
| `results/development/` | Prompt compliance and numerical accuracy on development problems. Calibration choices and unsuccessful settings remain visible. |
| `results/integration/` | Actual execution of all five training branches, state restoration and endpoint saving on a small model. Its low baseline prevents a recovery conclusion. |
| `results/benchmark/` | A completed CPU benchmark: 50 rollout rounds, 14 optimizer updates, 648.1 seconds, 3.115 GiB peak RSS. Its 24 audit checks pass. The earlier interrupted attempt is retained. |
| `results/development_training/` | Complete two-seed, five-branch comparison, 108 actual optimizer updates, per-seed endpoints and 76 paired comparisons. The observed recovery comparison remains unresolved. |

In both Qwen seeds, rollback at external round 26 exactly matches the corresponding clean state at round 14 after twelve replayed rounds and eight actual updates. This includes adapters, buffers, nonzero optimizer moments, scheduler, RNG and data cursor. It validates restoration, not accuracy recovery or equivalence with the clean endpoint at round 26. The [diagnostic update note](provenance/real_update_probe_note.md) records a separate early probe's optimizer settings.

The [reproduction guide](docs/REPRODUCIBILITY.md) gives the archive restoration, independent scoring, source/checkpoint audit and test commands. The current software suite passes 179 tests. The original source for every completed training run is preserved separately; future eligibility checks were strengthened only after the main run completed.

The [preparation guide](docs/PREPARE_RESEARCH.md) provides the larger unrun development configuration and a validated way to freeze a future research run from qualifying evidence.

The [research protocol](docs/RESEARCH_PROTOCOL.md) separates exploratory evidence from a frozen-protocol comparison. The [related-work review](docs/RELATED_WORK.md) explains the existing recovery literature and the project's narrower contribution. The [decision log](docs/DECISIONS.md) records changes made during development.

The [research readiness assessment](docs/RESEARCH_READINESS.md) maps the evidence to the submitted course commitments and the remaining publication question. A [post-hoc endpoint sensitivity check](results/statistical_sensitivity_20261130/ENDPOINT_SENSITIVITY.md) independently rescores all 640 final records; its exact paired tests establish no rollback-versus-continuation endpoint advantage.

Third-party dataset attribution is recorded in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The repository remains private unless its owner explicitly changes visibility.

### Run locally

Use Python 3.10 or later and a suitable PyTorch installation. The CPU environment used here is recorded in `requirements-cpu-tested.txt`; installing that file on Colab would replace its GPU installation and is unnecessary.

```bash
python -m pip install -e '.[test]'
python -m pytest tests -q
python scripts/audit_midterm.py
python scripts/run_experiment.py --config configs/integration_cpu.json --output results/integration
```

Analyze a completed run using its exact generated directory:

```bash
python scripts/analyze_experiment.py --run results/integration/RUN_DIRECTORY --out analysis/RUN_DIRECTORY
```

The source/evidence package and Git repository exclude checkpoint tensor files. Restore the companion checkpoint archive before running an audit that verifies every checkpoint byte. The recorded hashes and checkpoint indexes remain in the source/evidence package.

The model revisions are pinned in `configs/models.lock.json`. Downloads and local compute are still required. Free model access does not imply free or unlimited GPU allocation.

### Run on Colab

Open `notebooks/Verifier_Recovery_Colab.ipynb` and follow [the run notes](docs/COLAB_RUN.md). The notebook checks the actual GPU, installs the project, runs software and archive checks, calibrates the model, and executes the feasibility stages. It contains no prefilled experimental outputs. Saved evidence and trained checkpoints are exported separately.

### Scientific limits

The current new task is controlled decimal arithmetic. It does not establish general reasoning degradation. Subtraction receives no training reward but appears in a fixed prompt example. The training rule is a KL-free, single-update group-relative objective, not a reproduction of every GRPO variant. Equal rollout rounds do not imply equal token or wall-clock compute. The random control matches its own counterfactual systematic error count, not the evolving output distribution of another branch. In this study, 23 of 24 random-mode batches had no alternative false-reward placement, so the error-placement comparison is weak.

An absent or uncertain deficit is a valid outcome. If no deficit is demonstrated, the analysis does not assign a recovery time. Publication and course grades depend on the completed evidence and its assessment, rather than the number of models or references.

### Historical notebook

The submitted T4 pilot is preserved at the link below. It contains the earlier inference experiment. The new training results in this package have their own recorded CPU runs and source snapshots.

<https://colab.research.google.com/drive/1iitjuRoXK4SSPOLE3LnLe_ULNMHWt-6-?usp=sharing>
