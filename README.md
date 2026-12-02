# Repairing verifier faults in RLVR

I have compared fixing a faulty reward rule and continuing training with restoring a clean checkpoint. The practical question is whether returning to a clean state improves recovery enough to justify losing the training completed after that checkpoint.

This matters for a team that finds a verifier bug during a training run and has to choose how to continue.

[Explore the study](https://rlvr-verifier-study.ishanbangroo.workers.dev) · [Reproduce the completed results](notebooks/Completed_RLVR_Results.ipynb) · [Poster, slides and script](presentation/README.md)

## What the completed study shows

In these three saved training histories, rollback did not beat fixing and continuing at the final 30-round endpoint. It stayed closer to the clean reference over the observed recovery period, partly because it began from a clean checkpoint.

| Outcome | Fix and continue | Full-state rollback |
| --- | --- | --- |
| Final exact addition accuracy | 92.529% | 90.902% |
| Average signed deficit below clean | 3.887 percentage points | 1.137 percentage points |
| Retained rollout rounds at the endpoint | 95 | 35 |

At round 20, the two strategies were nearly tied, at 91.553% and 91.634%. The final gap appeared in the last ten rounds. Rollback passed the five-point recovery threshold immediately after restoration, so that threshold result does not demonstrate faster learning.

The final rollback-minus-continuation difference was −1.628 percentage points. Its conditional paired-question bootstrap interval was [−2.246, −1.025], while the prespecified Hoeffding sensitivity interval was [−7.630, 4.374]. Both condition on the three selected histories. Neither measures uncertainty across new training histories.

These results use 2,048 held-out addition questions per check, a pinned Qwen2.5-0.5B-Instruct model and rank-8 LoRA. Training uses eight prompts with eight responses per prompt and at most one group-relative policy update per rollout round. A round with equal rewards produces no update. Rollout rounds are therefore not optimizer updates or equal compute.

The numerical verifier fault accepts wrong answers up to 10% below the correct result. For a correct answer of 20.00, the faulty interval is [18.00, 20.00). An independent exact checker evaluates the saved answers.

[Exact tables, figures and analysis](studies/late_repair_20261201/completed/) · [Frozen follow-up protocol](studies/late_repair_20261201/prepared/source_bundle/protocol.md)

## What remains unresolved

- The final strategies retain different amounts of training. Matching the future budget does not remove that difference.
- The saved clean round-35 checkpoints exist, but their missing evaluation on the late-study holdout has not yet been completed.
- Subtraction stayed around 89.2–91.0% at the two measured endpoints. That limited check does not establish that the fault had no effect on other tasks.
- A strategy-selection predictor has not been tested on independent new histories.
- Full-state rollback changes weights, optimizer state, random state and data position together. The observed difference does not identify one causal component.

The research gap is the repair decision under explicit training budgets, together with its effects on other tasks and whether pre-repair measurements help predict the better choice. This project does not claim to introduce checkpoint restoration.

## Further experiments

The [2 December extension](studies/retained_training_extension_20261202/) separates three additions. It is prepared to evaluate the missing clean reference, compares strategies at equal retained rollout depth, and expands the arithmetic task panel. A separate collection and prediction pipeline uses new source histories and keeps entire histories together when separating development from evaluation.

The [frozen optimizer-state experiment](studies/state_repair_extension_20261201/) instead compares keeping and resetting Adam state at the same faulty weights, with clean-state controls. This tests a narrower intervention than complete rollback.

These additions are preparation, not completed research findings. On 2 December, the live Colab check found no active sessions and GPU allocation failed. The preserved extension folder contained only the earlier compatibility check, which made zero fresh-holdout calls. [Current execution record](docs/PROJECT_STATUS_20261202.md)

All scheduled outcomes, including null results and failures, remain part of the report. A positive result or conference acceptance is not an execution requirement.

## Earlier evidence remains available

The original frozen three-history comparison was inconclusive. Rollback minus continuation was +0.146 percentage points, with conditional interval [−0.456, 0.749]. None of those histories met its prespecified damage threshold, so recovery time was not assessed. The later correction time was chosen after that result, then frozen before collecting the separate late-study holdout responses.

[Original completed results](docs/FINAL_RESULTS_20261201.md) · [Original protocol](docs/T4_RECOVERY_PROTOCOL.md) · [Development qualification](docs/QUALIFICATION_RESULTS_T4.md)

A separate inference study compared sixteen model implementations on eighty shared questions, with 1,280 saved responses. It measures susceptibility to an incorrect verifier, not sixteen independent training replications. Its unsuccessful requests, exact outputs and analyses are retained.

[Inference comparison](studies/verifier_susceptibility_20261130/README.md) · [Post-hoc rule sensitivity](studies/posthoc_fault_sensitivity_20261201/FINDINGS.md)

## Reproduction and sources

The [current research draft](paper/RLVR_Recovery_Study_Draft.md) brings the original and late comparisons together. It reports the null result, the later tradeoff and the limits on interpretation. Prepared experiments are listed separately from completed evidence.

The completed-results notebook verifies saved analysis bytes and recreates figures on CPU. Its optional raw-evidence mode repeats the frozen scoring and analysis without model calls. The late-study independent audit checked 170,496 responses with zero scoring disagreements. Software checks verify implementation behavior and are not additional experimental results.

Large response archives and checkpoint tensors are preserved separately. [Archive hashes and restoration](docs/EVIDENCE_ARCHIVES.md) · [Reproduction guide](docs/REPRODUCIBILITY.md)

```bash
python -m pip install -e '.[test]'
python -m pytest tests -q
```

The historical [paper](paper/RLVR_Verifier_Study.md), [related work](docs/RELATED_WORK.md), [decision record](docs/DECISIONS.md) and [publication assessment](studies/late_repair_20261201/completed/reproduction/PUBLICATION_ASSESSMENT.md) retain the evidence available at their dates. The new extension must be completed and audited before it can change the scientific conclusions.

[Third-party attribution](THIRD_PARTY_NOTICES.md) · [Public materials policy](docs/PUBLIC_MATERIALS_POLICY.md)
