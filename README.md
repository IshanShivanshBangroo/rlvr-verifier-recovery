# Optimizer state and recovery after verifier errors

This project examines recovery after systematic reward errors in reinforcement learning with verifiable rewards. The completed study compares optimizer interventions in Qwen2.5-Instruct at 0.5B and 1.5B, and checkpoint rollback at 0.5B.

[Completed results and figures](final_results/) · [Colab results notebook](https://colab.research.google.com/github/IshanShivanshBangroo/rlvr-verifier-recovery/blob/main/notebooks/Final_Results.ipynb) · [Analysis source](final_results/analysis_source/) · [Aggregate tables](final_results/summaries/)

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

Open the Colab notebook above and upload the private `IST597_002_Conference_Analysis.zip` when prompted. The notebook verifies its exact SHA-256 before extraction. It then installs the pinned analysis dependencies and runs the complete CPU verification package.

The public release contains source code, aggregate tables and figures. Individual saved responses, question vectors, checkpoints and the private analysis ZIP are excluded. The public Python files document the implementation; their complete inputs are supplied through the private package.

With that package, the checks rescore 368,640 saved evaluation responses, reproduce 100 paired contrasts and intervals, separately verify the fresh endpoint, and rebuild seven vector figures. The notebook does not retrain models or rerun GPU inference.

## Earlier studies

The directories below preserve earlier protocols and intermediate evidence. Their status notes describe the stage when they were written. The completed results linked above provide the current findings.

- [Original 0.5B experiment](docs/FINAL_RESULTS_20261201.md)
- [Late correction study](studies/late_repair_20261201/)
- [Matched retained training extension](studies/retained_training_extension_20261202/)
- [Optimizer state study](studies/state_repair_extension_20261201/)
- [1.5B study](studies/model_scale_replication_1p5b/)
- [Third-party notices](THIRD_PARTY_NOTICES.md)

Ishan Shivansh Bangroo, The Pennsylvania State University. IST 597-002 final research project.
