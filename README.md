# Optimizer state and recovery after verifier errors

This project examines recovery after systematic reward errors in reinforcement learning with verifiable rewards. All experiments reported in the final report are complete. The study compares optimizer interventions in Qwen2.5-Instruct at 0.5B and 1.5B, and checkpoint rollback at 0.5B. The complete counts and evidence links are recorded in [COMPLETION.md](final_results/COMPLETION.md).

[Completed results and figures](final_results/) · [Colab results notebook](https://colab.research.google.com/github/IshanShivanshBangroo/rlvr-verifier-recovery/blob/main/notebooks/Final_Results.ipynb) · [Complete analysis and evidence](final_results/analysis/) · [Completion record](final_results/COMPLETION.md) · [Aggregate tables](final_results/summaries/)

## Completed findings

| Comparison | Estimate in percentage points | Paired 95% interval |
|---|---:|---:|
| 1.5B, clearing moments after faulty training with restarted counters, average over repair | +1.324 | [+0.727, +1.953] |
| 1.5B, difference in that benefit between faulty and clean training | +1.389 | [+0.770, +2.040] |
| 1.5B, full reset minus retention at the endpoint on 8,192 new questions | +0.252 | [+0.081, +0.419] |
| 0.5B, rollback minus continuation after 30 new repair rounds | −1.628 | [−2.246, −1.025] |
| 0.5B, rollback minus continuation at 95 retained rounds | −0.146 | [−0.749, +0.456] |

The optimizer experiment holds starting weights fixed within each source and history. The counter control separates clearing Adam's moments from restarting its step count. Clearing moments helped the affected 1.5B policies more over the repair period. The fresh endpoint evaluation found a small average gain from a full reset, with a decline in one history.

The 0.5B rollback comparison shows why the definition of recovery matters. Rollback immediately restored a clean policy and met a sustained proximity criterion in all three histories. Continuation achieved higher final accuracy after 30 additional rounds. Giving rollback enough extra rounds to match retained training left the endpoint difference uncertain.

All intervals resample questions and condition on three histories per model size. More questions improve precision for these saved policies. They do not establish consistency over new training runs or broader tasks. The later controls and new question panel are follow-up analyses and retain their separate interpretation.

## Reproduce the completed analysis

Open the Colab notebook above and run its cells in a CPU runtime. It downloads this repository, installs the pinned dependencies and verifies the completed analysis. No file upload, model download or GPU is required.

For a local checkout, run these commands from the repository root.

```bash
python -m pip install -r final_results/analysis/requirements.txt
python -B final_results/analysis/run_checks.py --plots rebuilt_figures
```

The public [analysis package](final_results/analysis/) contains the saved arithmetic responses, paired question vectors, source settings and integrity records needed for these checks. It rescores 368,640 evaluation responses, reproduces 100 paired contrasts and intervals, separately verifies the fresh endpoint and rebuilds seven vector figures. Use a new output directory for each figure build.

All experiments in the final report have finished. The limitations about three histories, task coverage and interpretation concern the evidence's scope. They do not indicate unfinished runs. The notebook verifies saved results and does not repeat GPU training or inference. Model checkpoints and operational recovery archives remain excluded.

## Earlier studies

The directories below preserve earlier protocols and intermediate evidence. Their status notes describe the stage when they were written. The completed results linked above provide the current findings.

- [Original 0.5B experiment](docs/FINAL_RESULTS_20261201.md)
- [Late correction study](studies/late_repair_20261201/)
- [Matched retained training extension](studies/retained_training_extension_20261202/)
- [Optimizer state study](studies/state_repair_extension_20261201/)
- [1.5B study](studies/model_scale_replication_1p5b/)
- [Third-party notices](THIRD_PARTY_NOTICES.md)

Ishan Shivansh Bangroo, The Pennsylvania State University. IST 597-002 final research project.
