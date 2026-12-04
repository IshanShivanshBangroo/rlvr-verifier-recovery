# Repairing verifier faults in RLVR

I compare fixing a faulty reward rule and continuing training with restoring a clean checkpoint. The completed evidence consists of an inconclusive original three-history experiment and an exploratory late-repair follow-up using the same histories. It describes these saved policies; a general repair rule has not been established.

[Explore the study](https://rlvr-verifier-study.louispaul.chatgpt.site) · [Reproduce the completed results](notebooks/Completed_RLVR_Results.ipynb)

## What the completed late comparison shows

In the retrospective follow-up, continuation had higher measured accuracy at the final 30-round endpoint. Rollback had a smaller average signed deficit below the clean reference across the four scheduled checks. This average includes its immediate return to a clean checkpoint. At the final check, continuation was closer to the clean reference.

| Outcome | Fix and continue | Full-state rollback |
| --- | --- | --- |
| Final exact addition accuracy | 92.529% | 90.902% |
| Average signed deficit below clean | 3.887 percentage points | 1.137 percentage points |
| Retained rollout rounds at the endpoint | 95 | 35 |
| Actual optimizer updates across three histories | 70 | 69 |
| Sampled training response tokens across three histories | 48,986 | 49,261 |
| Measured training-round time across three histories | 884.391 seconds | 924.743 seconds |

The work totals cover the 30 additional rounds per history and exclude evaluation, restoration and previously incurred training. They are observed costs, not equal-compute controls. [Recorded incremental work](studies/late_repair_20261201/completed/analysis/incremental_costs.csv)

At round 20, the two strategies were nearly tied, at 91.553% and 91.634%. The final gap appeared in the last ten rounds. Rollback passed the five-point recovery threshold immediately after restoration, so that threshold result does not demonstrate faster learning.

The final rollback-minus-continuation difference was −1.628 percentage points. Its conditional paired-question bootstrap interval was [−2.246, −1.025], while the prespecified Hoeffding sensitivity interval was [−7.630, 4.374]. Both condition on the three selected histories. Neither measures uncertainty across new training histories.

These results use 2,048 held-out addition questions per check, a pinned Qwen2.5-0.5B-Instruct model and rank-8 LoRA. Training uses eight prompts with eight responses per prompt and at most one group-relative policy update per rollout round. A round with equal rewards produces no update. Rollout rounds are therefore not optimizer updates or equal compute.

The numerical verifier fault accepts wrong answers up to 10% below the correct result. For a correct answer of 20.00, the faulty interval is [18.00, 20.00). An independent exact checker evaluates the saved answers.

[Exact tables, figures and analysis](studies/late_repair_20261201/completed/) · [Frozen follow-up protocol](studies/late_repair_20261201/prepared/source_bundle/protocol.md)

## What remains unresolved

- The final strategies retain different amounts of training. Matching the number of future rollout rounds does not remove that difference or equalize compute.
- The saved clean round-35 checkpoints exist, but their missing evaluation on the late-study holdout has not yet been completed.
- Subtraction stayed around 89.2–91.0% at the two measured endpoints. That limited check does not establish that the fault had no effect on other tasks.
- A strategy-selection predictor has not been tested on independent new histories.
- Full-state rollback changes weights, optimizer state, random state and data position together. The observed difference does not identify one causal component.

The research question concerns the repair decision under explicit training budgets, its effects on other tasks and whether pre-repair measurements help predict the better choice. This project does not claim to introduce checkpoint restoration.

## Further experiments

The [retained-depth extension](studies/retained_training_extension_20261202/) is prepared to evaluate the missing clean reference, compare strategies at equal retained rollout depth, and expand the arithmetic task panel. The matched-depth arm gives rollback 60 extra correct-reward rounds to reach 95 retained rounds. It compares a different allocation of future work; it does not isolate training depth from reward history, random sampling, optimizer updates or compute. A separate collection and prediction pipeline uses new source histories and keeps entire histories together when separating development from evaluation.

The [frozen optimizer-state experiment](studies/state_repair_extension_20261201/) instead compares keeping and resetting Adam state at the same faulty weights, with clean-state controls. This tests a narrower intervention than complete rollback.

The 0.5B optimizer-state experiment passed its version-2 qualification and is running with verified private snapshots. Its final scientific audit and analysis remain pending. The [separate 1.5B comparison](studies/model_scale_replication_1p5b/) uses three fresh histories, the same five repair conditions and the same protected question panel. Its bounded technical qualification is queued after the audited 0.5B run. No completed 1.5B recovery result is claimed. [Execution record](docs/EXECUTION_CHECK_20261203.md)

All scheduled outcomes, including null results and failures, remain part of the report. A positive result or conference acceptance is not an execution requirement.

## Earlier evidence remains available

The original frozen three-history comparison was inconclusive. Rollback minus continuation was +0.146 percentage points, with conditional interval [−0.456, 0.749]. None of those histories met its prespecified damage threshold, so recovery time was not assessed. The later correction time was chosen after that result, then frozen before collecting the separate late-study holdout responses.

[Original completed results](docs/FINAL_RESULTS_20261201.md) · [Original protocol](docs/T4_RECOVERY_PROTOCOL.md) · [Development qualification](docs/QUALIFICATION_RESULTS_T4.md)

A separate inference study compared sixteen model implementations on eighty shared questions, with 1,280 saved responses. It measures susceptibility to an incorrect verifier, not sixteen independent training replications. Its unsuccessful requests, exact outputs and analyses are retained.

[Inference comparison](studies/verifier_susceptibility_20261130/README.md) · [Post-hoc rule sensitivity](studies/posthoc_fault_sensitivity_20261201/FINDINGS.md)

## Reproduction and sources

The [current research draft](paper/RLVR_Recovery_Study_Draft.md) brings the original and late comparisons together. It reports the null result, the later tradeoff and the limits on interpretation. Prepared experiments are listed separately from completed evidence.

The [contribution assessment](docs/RESEARCH_CONTRIBUTION_ASSESSMENT.md) compares the evidence with prior work and specifies the controls needed for a stronger state-repair claim. Its proposed pilot is separate from the unchanged frozen studies and has no results.

The [reporting audit](results/reporting_audit_20261204.json), reproduced by [this arithmetic check](analysis/audit_reported_summaries.py), recalculates the existing counts, means, signed-deficit summary and work totals. It is not a new experiment or a raw-response rescore.

The completed-results notebook verifies saved analysis bytes and recreates figures on CPU. Its optional raw-evidence mode repeats the frozen scoring and analysis without model calls. The late-study independent audit checked 170,496 responses with zero scoring disagreements. Software checks verify implementation behavior and are not additional experimental results.

Large response archives and checkpoint tensors are preserved separately. [Archive hashes and restoration](docs/EVIDENCE_ARCHIVES.md) · [Reproduction guide](docs/REPRODUCIBILITY.md)

```bash
python -m pip install -e '.[test]'
python -m pytest tests -q
```

The historical [paper](paper/RLVR_Verifier_Study.md), [related work](docs/RELATED_WORK.md), [decision record](docs/DECISIONS.md) and [publication assessment](studies/late_repair_20261201/completed/reproduction/PUBLICATION_ASSESSMENT.md) retain the evidence available at their dates. The new extension must be completed and audited before it can change the scientific conclusions.

[Third-party attribution](THIRD_PARTY_NOTICES.md) · [Public materials policy](docs/PUBLIC_MATERIALS_POLICY.md)
