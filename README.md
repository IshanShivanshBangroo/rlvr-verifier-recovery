# Training effects and cross-model exposure under a numerical verifier fault

This project measures how a structured numerical verifier error changes training outcomes and apparent inference accuracy. The completed evidence comprises two T4 development training runs and 1,280 saved outputs from sixteen model implementations on eighty shared questions. A separate frozen recovery comparison remains incomplete. Its paid T4 continuation was verified running at 22:10 Eastern on 30 November 2026; it is not presented as a completed result.

**Completed sixteen-implementation inference study:** the faulty verifier awarded credit to incorrect answers on 13/80 questions for local Qwen2.5-0.5B, 3/80 for Mistral Small 3.1, and 1/80 each for Qwen2.5 Coder 32B and Llama 4 Scout. Twelve implementations had zero recorded false awards, with substantially different accuracy, formatting and completion profiles. Independent scoring reproduced all 1,280 records, and a separate bootstrap implementation reproduced all sixteen endpoint intervals and 120 exploratory paired intervals. See [the evidence and reproduction guide](studies/verifier_susceptibility_20261130/README.md) and [the complete paper](paper/RLVR_Verifier_Study.md).

**Completed T4 qualification:** both training seeds passed the declared exposure, random-control and target-deficit gates. The study executed 190 rollout rounds and 117 optimizer updates, retaining 24,008 real response records. Independent rescoring found no discrepancies, and all 24 inventory/lineage checks passed. On 256 held-out addition questions, systematic-fault accuracy fell from 221 correct before the fault to 205 and 208, respectively; clean controls reached 230 and 232. All these held-out answers satisfied the format and completion rules. The paired estimates support numerical competence loss within this two-seed development setting. See [the audited T4 results](docs/QUALIFICATION_RESULTS_T4.md) and [figures with exact source tables](results/qualification_figures_t4/FIGURES.md).

**Recovery study running, endpoint incomplete.** At 22:10 Eastern on 30 November 2026 (`2026-12-01T03:10:16Z`), the paid Tesla T4 trainer was active. The manifest contained five of fifteen completed branches, all for seed 1173. Seed 1271 was in the shared faulty prefix, with next round 25 and committed sequence 72. The latest verified Drive backup captured sequence 63; the reporting cell remained queued. These are dated progress observations, not a completed research endpoint or completed-run audit. The separately frozen three-seed, five-condition study uses 2,048 held-out questions per task. The first seed's saved discovery measurement has a clean-minus-faulty addition gap of 45/2,048, or 2.1973 percentage points. It does not pass the required deficit above five points, so recovery time remains not assessed under the all-seed gate. This partial measurement is not the completed three-seed primary result. A preceding real GPU replay independently reproduced 64 training responses, one update, the complete resulting training state and 16 greedy evaluations. See the [active study record](docs/ACTIVE_T4_STUDY.md), [attachment alignment and completion checklist](docs/FINALIZATION_ALIGNMENT_20261130.md), [frozen protocol](docs/T4_RECOVERY_PROTOCOL.md), and [actual replay evidence](results/t4_real_replay_audit/manifest.json). The earlier GPU limit and paid restart remain documented in the [continuation record](docs/PAID_T4_RESUME_20261130.md).

**Earlier CPU comparison, retained:** the smaller two-seed, five-branch study executed 196 rollout rounds and 108 optimizer updates, saving 1,568 training responses and 2,944 evaluation responses. Its audits passed, but it did not establish a target-task deficit or a recovery advantage. It remains part of the development record, alongside the historical inference pilot. See [the earlier measured results](docs/RESULTS.md), [qualification protocol](docs/NEXT_STUDY_DESIGN.md), and [frozen T4 execution notes](docs/COLAB_QUALIFICATION.md).

### What is implemented

- Exact numerical checking, a systematic false-positive rule, and a within-batch count-matched random control.
- Pinned public models with LoRA adaptation and one fresh group-relative policy update per informative rollout batch.
- Clean, never-fixed, repair-and-continue, rollback, and random-control branches.
- Disjoint arithmetic problem pairs, separate development and test data, and an optional pre-training reliability screen.
- Checkpoints containing adaptation weights, optimizer, scheduler, random state and data cursor, with verification of the frozen base model.
- Raw generation records, actual optimizer-update counts, runtime measurements, checksums and checkpoint lineage.
- Independent rescoring, paired problem-level bootstrap intervals, and figures generated from saved records.

The main record audit recomputes scores using the project evaluator. A second audit, `scripts/audit_scoring_independent.py`, uses separate parsing logic and exact rational arithmetic without importing that evaluator. It independently checked all 24,008 T4 qualification records with zero discrepancies, both in Colab and after download. The preceding CPU runs have a separate 5,888-record audit, including all 4,512 records in the earlier two-seed comparison. The historical pilot has its own separately implemented audit.

The software tests use small constructed fixtures to check implementation behavior. Those fixtures are not research results. The experiment results use actual pretrained models.

### Evidence and interpretation

| Artifact | What it establishes |
| --- | --- |
| `results/midterm_20261023/` | Historical inference on 1,024 saved responses, reward-placement comparisons, and a reproducible audit. There were no policy updates. |
| `results/development/` | Prompt compliance and numerical accuracy on development problems. Calibration choices and unsuccessful settings remain visible. |
| `results/integration/` | Actual execution of all five training branches, state restoration and endpoint saving on a small model. Its low baseline prevents a recovery conclusion. |
| `results/benchmark/` | A completed CPU benchmark: 50 rollout rounds, 14 optimizer updates, 648.1 seconds, 3.115 GiB peak RSS. Its 24 audit checks pass. The earlier interrupted attempt is retained. |
| `results/development_training/` | Complete two-seed, five-branch comparison, 108 actual optimizer updates, per-seed endpoints and 76 paired comparisons. The observed recovery comparison remains unresolved. |
| `results/qualification_training_t4/` | Completed two-seed clean/systematic/random qualification: 12,160 training, 2,048 screening and 9,800 evaluation responses; documented addition loss and passed development gates. No recovery rounds. |
| `results/qualification_analysis_t4_local/` and `results/qualification_figures_t4/` | Independent local audit, paired endpoint intervals, exposure and control diagnostics, reliable-cohort results, exact source tables and reproducible figures. |

In both earlier CPU Qwen seeds, rollback at external round 26 exactly matches the corresponding clean state at round 14 after twelve replayed rounds and eight actual updates. This includes adapters, buffers, nonzero optimizer moments, scheduler, RNG and data cursor. It validates restoration, not accuracy recovery or equivalence with the clean endpoint at round 26. The [diagnostic update note](provenance/real_update_probe_note.md) records a separate early probe's optimizer settings.

The [reproduction guide](docs/REPRODUCIBILITY.md) gives the archive restoration, independent scoring, source/checkpoint audit and test commands. On 30 November, the full repository suite produced **279 passed in 27.31 seconds**, with no skips. The original frozen code-only follow-up suite separately produced **276 passed and one skipped**; its skipped historical-data test requires the archive included in the full repository. The full repository also includes three runtime-projection tests. The current focused review passed 44 existing statistical tests and all 29 completion-audit, reporting and orchestration tests, including two new chart-validation tests. These test sets overlap with earlier suites and must not be added together as independent checks. The complete qualification analysis was also rerun successfully, including checkpoint gates. Test fixtures are software checks, not model evidence. The original scientific source and records for every completed run remain preserved.

The [sixteen-implementation study](studies/verifier_susceptibility_20261130/README.md) is complete. Its original precollection protocol and resource amendment remain unchanged, alongside every retained response, failed-attempt receipt and extra local observation. A separately committed exploratory diagnostic changes the thinking setting for two existing models; this is a comparison of configurations, not additional independent models.

The [finalization review](docs/FINALIZATION_REVIEW_20261130.md) records the executed checks and the remaining completed-run requirements. Additional independent screening, random-assignment replay, cost and checkpoint checks are provided under [tools/finalization](tools/finalization/), with supporting notes under [docs/review_20261130](docs/review_20261130/). Their completed-run audit remains pending; adding or testing an audit does not create additional model results. The [current review notes](docs/review_20261130/current/) record the methods, literature, statistical and Cloudflare checks. A separate [current validation receipt](tools/finalization/validation_review_20261130.json) records 6,462 selected saved-response scores independently reproduced without discrepancy and the report-only trajectory correction. Historical queue and validation receipts remain unchanged.

The [post-T4 audit and preparation guide](docs/POST_T4_AUDIT.md) provides the guarded route to a fresh recovery study. Its [precision addendum](docs/CONFIRMATORY_PRECISION.md) replaces the earlier clean-versus-faulty sample-size proxy with a conservative plan for the actual recovery contrast. Preparing a study does not execute it.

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

The Git repository contains source, readable analyses, exact figure tables and provenance receipts. Large raw T4 records, checkpoint tensors and duplicate evidence trees remain in the complete immutable archives listed in [EVIDENCE_ARCHIVES.md](docs/EVIDENCE_ARCHIVES.md). Restore those archives before an audit that requires every raw response or checkpoint byte. The recorded hashes and checkpoint indexes remain available for comparison.

The model revisions are pinned in `configs/models.lock.json`. Downloads and local compute are still required. Free model access does not imply free or unlimited GPU allocation.

### Run on Colab

Open `notebooks/Verifier_Recovery_Colab.ipynb` and follow [the run notes](docs/COLAB_RUN.md). The notebook checks the actual GPU, installs the project, runs software and archive checks, calibrates the model, and executes the feasibility stages. It contains no prefilled experimental outputs. Saved evidence and trained checkpoints are exported separately.

### Scientific limits

The current task is controlled decimal arithmetic. It does not establish general reasoning degradation. Subtraction receives no training reward but appears in a fixed prompt example. The training rule is a KL-free, single-update group-relative objective, not a reproduction of every GRPO variant. Equal rollout rounds do not imply equal token or wall-clock compute. The random control matches its own counterfactual systematic error count, not the evolving output distribution of another branch. In the earlier CPU comparison, 23 of 24 random-mode batches had no alternative false-reward placement. In the T4 qualification, placement could vary in 22 of 60 random rounds and the realized assignment differed in 20. The stronger control is informative in those rounds, while cumulative false-reward counts still differ across trained branches.

An absent or uncertain deficit is a valid outcome. The frozen operational recovery criterion requires accuracy no more than five percentage points below clean at **three consecutive scheduled evaluations**. This is a one-sided performance threshold, not a requirement to stay within five points on both sides. Pointwise paired intervals are reported separately; the crossing is not a statistical equivalence claim. If the discovery gate fails, recovery is not assessed and no recovery time is assigned. The final fixed-budget rollback-versus-continuation comparison still requires the complete prescribed run. Publication readiness and a particular course grade are not established by this repository, the partial results or the number of models tested.

### Historical notebook

The submitted T4 pilot is preserved at the link below. It contains the earlier inference experiment. The subsequent CPU and T4 training studies have separate raw records, audits and source snapshots.

<https://colab.research.google.com/drive/1iitjuRoXK4SSPOLE3LnLe_ULNMHWt-6-?usp=sharing>

