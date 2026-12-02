# Verifier faults, corrected continuation and complete-state rollback

**Late-correction follow-up completed and independently replayed.** All twelve trajectories finished on 1 December 2026. The frozen analysis and independent scoring audit were rerun in Colab from raw responses, reproducing all seven CSV tables and both receipts byte for byte. Open the [executed results notebook](notebooks/Completed_RLVR_Results.ipynb), [completed follow-up tables and figures](studies/late_repair_20261201/completed/), [execution record](docs/ACTIVE_LATE_REPAIR_20261201.md), and [publication assessment](studies/late_repair_20261201/completed/reproduction/PUBLICATION_ASSESSMENT.md).

**Original detailed preflight recovered and verification repeated.** The [runtime receipt](studies/late_repair_20261201/completed/reproduction/run_proof/preflight.json) now accompanies its historical summary, with its original size and SHA-256 verified against the preserved archive. A fresh CPU analysis reproduced all seven follow-up tables and both audit/analysis receipts byte for byte; independent scoring checked 170,496 responses with zero disagreements. All 62 files in the preceding release matched their recorded bytes, and all 13 default notebook code cells passed again. The [continuation record](docs/CONTINUATION_RECORD_20261201.md) brings together the complete evidence history, recovered course requirements, current deliverables and remaining video/submission checks. These checks add no new model responses or training updates.

**Earlier operational recovery and final accuracy favor different strategies.** On 2,048 fresh addition questions per check, full-state rollback first qualified at post-restoration round 0 and satisfied the three-check confirmation requirement at round 20, for all three selected histories. Its time-averaged deficit below clean was 1.137 points, compared with 3.887 for corrected continuation. At the fixed 30-round endpoint, continuation achieved 92.529% addition accuracy and rollback 90.902%. Rollback minus continuation was **-1.628 percentage points**, with conditional question-bootstrap interval **[-2.246, -1.025]** and prespecified Hoeffding sensitivity interval **[-7.630, 4.374]**. This comparison conditions on the three existing histories. It does not establish a general winner or a new-seed population effect.

The original result below remains unchanged. The late study was selected after observing the original experiment, then frozen before its new held-out responses. The notebook distinguishes the two studies, preserves the original null result and failed eligibility gate, and performs no new training by default. The dated paper, poster and presentation PDFs incorporate the completed follow-up, with retained sources and artifact references in the [late delivery record](studies/late_repair_20261201/completed_delivery/DELIVERY_STATUS.md). The final video and course submission status remain unverified.

This project measures how a structured numerical verifier error changes training outcomes and apparent inference accuracy. The completed evidence comprises a frozen three-seed, five-branch T4 study, two preceding T4 development training runs, and a separate inference comparison with 1,280 saved outputs from sixteen model implementations on eighty shared questions. The fresh training study uses one pinned Qwen2.5-0.5B-Instruct model. The sixteen inference implementations are not sixteen training replications or independent model families. The [full paper](paper/RLVR_Verifier_Study.md), [completed results](docs/FINAL_RESULTS_20261201.md) and [current paper scope](docs/FINAL_PAPER_SCOPE_20261201.md) describe these evidence sets separately.

**Completed frozen primary endpoint.** Run `20261130T053915Z-research-4cdace5f` completed at 03:29:04 Eastern on 1 December 2026. All fifteen seed-branch combinations and all thirty seed-branch-task endpoints are present, each endpoint containing 2,048 held-out questions. At external round 65, rollback obtained 5,619/6,144 correct addition answers and corrected continuation 5,610/6,144. The equally weighted three-seed difference is **+0.146 percentage points**, with a conditional 95% paired-question bootstrap interval of **[-0.456, 0.749]** points. The separate Hoeffding sensitivity interval is [-5.856, 6.149] points. Neither superiority nor equivalence is established. The bootstrap resamples 2,048 shared question identities while retaining each three-seed vector; it does not estimate a training-seed population effect.

**Recovery time was not assessed.** None of the three seeds met the frozen discovery deficit above five percentage points. Their clean-minus-faulty gaps were 2.197, 1.172 and 1.709 points. All six continuation/rollback recovery-time entries therefore remain `not_assessed`, with no onset or confirmation time assigned. This is a completed experiment with an unmet scientific eligibility condition. Seed 1173 also missed the informative random-control diagnostic, with seven choice batches against the required eight. Its saved random assignments replayed correctly, as did all thirty assignments in each of the other two seeds. Every seed and endpoint remains in the result.

**Completed sixteen-implementation inference study:** the faulty verifier awarded credit to incorrect answers on 13/80 questions for local Qwen2.5-0.5B, 3/80 for Mistral Small 3.1, and 1/80 each for Qwen2.5 Coder 32B and Llama 4 Scout. Twelve implementations had zero recorded false awards, with substantially different accuracy, formatting and completion profiles. Independent scoring reproduced all 1,280 records, and a separate bootstrap implementation reproduced all sixteen endpoint intervals and 120 exploratory paired intervals. See [the evidence and reproduction guide](studies/verifier_susceptibility_20261130/README.md) and [the complete paper](paper/RLVR_Verifier_Study.md).

**Completed T4 qualification:** both training seeds passed the declared exposure, random-control and target-deficit gates. The study executed 190 rollout rounds and 117 optimizer updates, retaining 24,008 real response records. Independent rescoring found no discrepancies, and all 24 inventory/lineage checks passed. On 256 held-out addition questions, systematic-fault accuracy fell from 221 correct before the fault to 205 and 208, respectively; clean controls reached 230 and 232. All these held-out answers satisfied the format and completion rules. The paired estimates support numerical competence loss within this two-seed development setting. See [the audited T4 results](docs/QUALIFICATION_RESULTS_T4.md) and [figures with exact source tables](results/qualification_figures_t4/FIGURES.md).

**Completed execution and integrity checks.** The saved independent scoring audit passed on 440,805 records with zero errors. All 24 recorded trajectory checks and all three complete-state replay checks passed. The supplemental audit reconstructed thirty random assignments per seed, retained the complete screened cohorts and checked resource accounting. All 62 manifest-listed analysis files match their recorded lengths and SHA-256 hashes, and the input inventories before and after reporting are identical. These checks establish execution and record consistency; they do not imply that every scientific diagnostic passed. The [completed evidence package](results/completed_research_20261201/), [study record](docs/ACTIVE_T4_STUDY.md) and [frozen protocol](docs/T4_RECOVERY_PROTOCOL.md) contain the supporting records. Earlier runtime interruptions and backups remain documented in the historical portion of the study record and the [continuation record](docs/PAID_T4_RESUME_20261130.md).

**Earlier CPU comparison, retained:** the smaller two-seed, five-branch study executed 196 rollout rounds and 108 optimizer updates, saving 1,568 training responses and 2,944 evaluation responses. Its audits passed, but it did not establish a target-task deficit or a recovery advantage. It remains part of the development record, alongside the historical inference pilot. See [the earlier measured results](docs/RESULTS.md), [qualification protocol](docs/NEXT_STUDY_DESIGN.md), and [frozen T4 execution notes](docs/COLAB_QUALIFICATION.md).

**Completed rule sensitivity:** all 1,280 saved inference outputs were additionally checked under fifteen numerical direction/width settings. The original 10% underestimate count remains eighteen; the same four implementations have events at 1%. This is post-hoc rescoring, with no additional trained models or new model calls. See [the specification, full tables and independent checks](studies/posthoc_fault_sensitivity_20261201/FINDINGS.md).

The reviewed 27-page paper PDF accompanies the separate delivery package. Its repository upload is pending; see the [exact binary inventory](docs/PENDING_REPORTING_BINARIES_20261201.md). The existing [completed presentation](presentation/README.md) and its source remain available. The [delivery record](docs/FINAL_DELIVERY_20261201.md) distinguishes the expanded paper from the earlier delivered version.

The original frozen study is complete. Do not resume or rerun it to regenerate these reporting artifacts. The separately authorized late-correction follow-up is also complete and has its own immutable preparation, raw archive, analysis and execution record.

### What is implemented

- Exact numerical checking, a systematic false-positive rule, and a within-batch count-matched random control.
- Pinned public models with LoRA adaptation and one fresh group-relative policy update per informative rollout batch.
- Clean, never-fixed, repair-and-continue, rollback, and random-control branches.
- Disjoint arithmetic problem pairs, separate development and test data, and an optional pre-training reliability screen.
- Checkpoints containing adaptation weights, optimizer, scheduler, random state and data cursor, with verification of the frozen base model.
- Raw generation records, actual optimizer-update counts, runtime measurements, checksums and checkpoint lineage.
- Independent rescoring, paired problem-level bootstrap intervals, and figures generated from saved records.

The main record audit recomputes scores using the project evaluator. A second audit, `scripts/audit_scoring_independent.py`, uses separate parsing logic and exact rational arithmetic without importing that evaluator. The completed research audit records 440,805 checked records with zero discrepancies, comprising 390,693 evaluation, 47,040 training and 3,072 screening records. Its 61,440 endpoint records are a subset of the evaluation total. Earlier checks independently reproduced all 24,008 T4 qualification records, both in Colab and after download. The preceding CPU runs have a separate 5,888-record audit, including all 4,512 records in the earlier two-seed comparison. The historical pilot has its own separately implemented audit.

The software tests use small constructed fixtures to check implementation behavior. Those fixtures are not research results. The experiment results use actual pretrained models.

### Evidence and interpretation

| Artifact | What it establishes |
| --- | --- |
| `results/completed_research_20261201/` | Completed frozen three-seed, five-branch study; all thirty 2,048-question endpoints; primary analysis, trajectory and scoring audits, full-state replay, supplemental diagnostics and exact report tables. Recovery time is ineligible in all three seeds. |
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

The [30 November finalization review](docs/FINALIZATION_REVIEW_20261130.md) preserves the checks and completion requirements recorded before this run finished. The completed [supplemental audit](results/completed_research_20261201/supplement/FINALIZATION_AUDIT.md) and [machine-readable summary](results/completed_research_20261201/supplement/finalization_summary.json) now provide the screening, random-assignment replay, cost and checkpoint results. The [earlier review notes](docs/review_20261130/current/) preserve methods, literature, statistical and Cloudflare checks. The dated [partial validation receipt](tools/finalization/validation_review_20261130.json), which reproduced 6,462 selected scores, remains unchanged alongside the historical queue receipts. The [1 December results record](docs/FINAL_RESULTS_20261201.md) is the current completion account.

The [post-T4 audit and preparation guide](docs/POST_T4_AUDIT.md) and [precision addendum](docs/CONFIRMATORY_PRECISION.md) preserve the preparation rationale. The frozen research endpoint is now complete; these historical preparation documents do not supersede its saved analysis.

The [research protocol](docs/RESEARCH_PROTOCOL.md) separates exploratory evidence from a frozen-protocol comparison. The [related-work review](docs/RELATED_WORK.md) explains the existing recovery literature and the project's narrower contribution. The [decision log](docs/DECISIONS.md) records changes made during development.

The [current paper scope](docs/FINAL_PAPER_SCOPE_20261201.md) maps the completed evidence to the course commitments and states its scientific limits. The earlier [readiness assessment](docs/RESEARCH_READINESS.md) is retained as development history. A [post-hoc endpoint sensitivity check](results/statistical_sensitivity_20261130/ENDPOINT_SENSITIVITY.md) independently rescored 640 endpoints from the earlier comparison; it is separate from the completed frozen research endpoint.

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

For completed results, open [Completed_RLVR_Results.ipynb](notebooks/Completed_RLVR_Results.ipynb). Its default path verifies embedded analysis bytes and regenerates figures on CPU. Its optional raw-evidence mode verifies the archived source and reconstructs the frozen analysis without model calls. Large raw archives remain in the private evidence folder, with exact hashes and restoration instructions in the completed package.

For historical training setup, open `notebooks/Verifier_Recovery_Colab.ipynb` and follow [the run notes](docs/COLAB_RUN.md). The notebook checks the actual GPU, installs the project, runs software and archive checks, calibrates the model, and executes the feasibility stages. It contains no prefilled experimental outputs. Saved evidence and trained checkpoints are exported separately.

### Scientific limits

The current task is controlled decimal arithmetic. It does not establish general reasoning degradation. Subtraction receives no training reward but appears in a fixed prompt example. The training rule is a KL-free, single-update group-relative objective, not a reproduction of every GRPO variant. Equal rollout rounds do not imply equal token or wall-clock compute. The random control matches its own counterfactual systematic error count, not the evolving output distribution of another branch. In the earlier CPU comparison, 23 of 24 random-mode batches had no alternative false-reward placement. In the T4 qualification, placement could vary in 22 of 60 random rounds and the realized assignment differed in 20. The stronger control is informative in those rounds, while cumulative false-reward counts still differ across trained branches.

An absent or uncertain deficit is a valid outcome. The frozen operational recovery criterion requires accuracy no more than five percentage points below clean at **three consecutive scheduled evaluations**, after eligibility is established. In the original round-35 intervention study, none of the three histories met the discovery eligibility threshold, so no recovery time is assigned there. The separate late follow-up passed its own fresh-question gate for all three histories and reports operational recovery under its frozen rule. For the original study, an unassessed recovery time means neither immediate recovery nor censored recovery failure; its completed primary endpoint interval includes zero. In the late follow-up, rollback first qualified at round 0 and confirmed at round 20, while two continuation histories lacked three consecutive qualifying checks by round 30. The late endpoint bootstrap interval excludes zero, while its prespecified Hoeffding sensitivity interval includes zero. Full-state replay confirms restoration and reproduction; rollback jointly changes model, optimizer, scheduler, random state and data position and retains fewer clean rounds than the full clean control. Neither a causal mechanism nor superiority, equivalence, generality across models, publication acceptance or a particular course grade follows from these results.

### Historical notebook

The submitted T4 pilot is preserved at the link below. It contains the earlier inference experiment. The subsequent CPU and T4 training studies have separate raw records, audits and source snapshots.

The private historical notebook is retained separately with the earlier execution records.


