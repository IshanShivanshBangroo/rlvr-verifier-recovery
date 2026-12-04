# 1.5B model comparison

This is a separate prospective, exploratory comparison using pinned Qwen2.5-1.5B-Instruct. No completed 1.5B recovery result is reported here. The active 0.5B experiment and its frozen inputs remain unchanged.

The three new histories use seeds 21173, 21271 and 21379. Each begins from the pinned 1.5B base model and a fresh rank-eight adapter. No 0.5B checkpoint or disposable qualification checkpoint initializes scientific training.

| Stage | Required evidence |
| --- | --- |
| Initial technical qualification | Real exact-reward update, full state restoration, measured memory and time, old development questions only |
| Prospective design freeze | Model, questions, history registry, source and repair schedules, controls and analysis fixed before source training |
| Source collection | 375 rounds, 24,000 sampled responses, 576 development-monitoring responses, independent audit and private backup |
| Source-specific qualification | All 15 arm initializations, batch-equivalence checks, one discarded update and restoration, no scientific holdout calls |
| Five-arm repair comparison | 450 rounds, 28,800 sampled training responses, 46,080 evaluation responses, independent audit, fixed analysis and verified private final archive |

The primary contrast is complete Adam reset minus retention at identical affected-policy weights, evaluated after 30 further rounds. The clean-policy keep/reset pair checks whether the reset effect also occurs after clean training. Restoring early weights with fresh Adam provides the fifth arm. All histories and adverse outcomes remain in the study, including histories with little or no realized false credit.

The test questions match the 0.5B component comparison and remain excluded from 1.5B qualification, source training and source monitoring. Cross-model comparisons are descriptive. Three histories do not establish a population-level training effect, and a difference between model checkpoints is not an isolated causal effect of parameter count. Complete reset does not identify which Adam component matters.

See the [full protocol](protocol.md), [claim boundaries](scope.md), [technical qualification](qualification/README.md), [source collection](source_collection/README.md) and [repair execution](repair/README.md). Generated input packages, raw outputs and checkpoints must stay in private storage outside the public source repository. A qualification receipt or source-only completion is not a completed recovery experiment.

The [pipeline driver](run_pipeline.py) orders the remaining stages after the initial technical qualification passes. It freezes the design before source training, independently audits all sources, binds checkpoint identities, qualifies the repair initializations, then runs and audits the full repair schedule. Use a pinned source checkout and the actual private paths:

```bash
python studies/model_scale_replication_1p5b/run_pipeline.py \
  --qualification PASSED_PRIVATE_QUALIFICATION \
  --original-source-run VERIFIED_ORIGINAL_INPUTS \
  --reference-prepared studies/state_repair_extension_20261201/prepared_v2 \
  --private-root PRIVATE_PERSISTENT_STUDY_DIRECTORY \
  --local-root LOCAL_STUDY_WORK_DIRECTORY \
  --source-hours 5.5 --repair-hours 6
```

Source and repair pauses stop downstream work and preserve the fixed cohort. Resume by repeating the same command with the same pinned implementation and paths. The driver restores missing local committed work from verified private backups. A failed qualification or audit requires review of the preserved failure; it does not authorize an automatic change of model, settings or enrolled histories. Only `completed_audited_analyzed` denotes full pipeline completion.
