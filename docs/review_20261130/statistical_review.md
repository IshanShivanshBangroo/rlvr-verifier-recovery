# Statistical completion review

Reviewed 30 November 2026. This review preserves the frozen scientific source, training design, questions, seeds, and primary analysis.

The bound primary analysis correctly estimates the equal-weight average rollback-minus-continuation effect for the three fixed trained policies. It resamples 2,048 common question IDs jointly across the three seeds. Its precision is conditional on those trained policies. It does not mistake the 6,144 seed-question rows for independent training replications and does not infer a population of future training seeds.

The primary interval uses the frozen 19,999-resample percentile bootstrap with seed 87103265. No uncentered bootstrap tail count is used as a hypothesis-test p value. The separate Hoeffding interval retains a roughly six-percentage-point half-width under independent question sampling. The three seed-specific addition McNemar tests use Holm adjustment within their specified secondary family. Subtraction, diagnostic metrics, other contrasts, and the supplemental contrasts remain exploratory. Neither a null result nor a degenerate bootstrap interval establishes equivalence.

The frozen protocol and current analyzer both require **three consecutive scheduled recovery checks**. The prior interim report's statement of two checks was a reporting error. No protocol amendment is needed. The all-seed discovery gate requires a clean-minus-faulty deficit above five percentage points for every seed. Seed 1173 does not pass, so recovery time remains unassigned for this run. This does not prevent reporting the frozen final endpoint comparison.

The main inventory audit checks full primary-test coverage but does not reconstruct the reliable screening cohort and enforce its complete coverage at every evaluation. The added standalone completion supplement fills that gap. It separately verifies the initial 128-question screen, all eight indexed samples per question, selection at seven or eight correct, and the same selected cohort at every scheduled point. This screen is operational. An individual exact one-sided 95 percent success-probability lower bound is approximately 0.529 for seven of eight correct, or 0.688 for eight of eight. Those are not simultaneous cohort bounds or proof of at least 80 percent competence on every selected question.

The random control preserves correct rewards and count-matches false positives against the systematic counterfactual on its own current batch. The new supplement reports genuine placement-choice batches separately from zero-error and forced-positive batches, reconstructs all legal assignments, and can replay the exact Python RNG draws from the saved pre-fault checkpoint in the recorded Python runtime. Systematic and random trajectories can accumulate different numbers of false rewards. Their comparison does not isolate placement at identical realized exposure.

The supplement also checks clean round-35 versus rollback external-round-65 equality in predictions, tokens, rollouts, and optionally full scientific checkpoint state. External branch metadata is intentionally excluded from the checkpoint equality check. Exact replay is an engineering property, not evidence of a positive accuracy effect.

Cost reporting needs care. A single evaluation duration is repeated in the addition, subtraction, and reliable-cohort summary rows. Summing those rows directly would overcount evaluation time. The new supplement deduplicates by branch and external round and verifies repeated values agree. It reports direct segment costs and post-discovery costs separately. Branch elapsed time already contains training and scheduled evaluations, so it must not be added to those component times. Rollback retains the already incurred faulty-window work in its accounting even though that learned state is discarded. Equal rollout rounds do not imply equal generated tokens, optimizer updates, or elapsed time.

## Executed checks

- Forty-four existing tests passed across primary inference, recovery decisions, endpoint sensitivity, and qualification analysis.
- Thirteen new completion-audit tests passed. They expose missing/duplicate questions, partial-run acceptance, missing cohort evaluations, count-mismatched random rewards, removed correct rewards, forced random assignments, duplicated evaluation time, and altered scientific states.
- The supplemental screen and discovery calculations were exercised against the existing immutable partial snapshot. All 106 selected questions were present at every saved evaluation. The 30-round fault window contained 98 false rewards over 23 questions and 15 mixed correct/false-reward groups, with 21 optimizer updates.
- In that snapshot, the clean-minus-faulty addition gap is 45/2,048, or 2.1973 percentage points. Its supplemental exploratory paired-question interval is [1.1230, 3.2715] points. The pre-fault-minus-faulty gap is 18/2,048, or 0.8789 points, with interval [-0.6836, 2.4414]. These are partial-run descriptive findings, not a completed primary result. The latter interval does not establish pre-fault competence loss.

## Run after the frozen primary analysis completes

```bash
python audit_completed_study.py \
  --run PATH_TO_COMPLETED_RUN \
  --primary-analysis PATH_TO_PRIMARY_ANALYSIS_JSON \
  --out PATH_TO_NEW_SUPPLEMENT_DIRECTORY \
  --checkpoint-states
```

The script rejects incomplete runs. It writes a failed receipt and exits nonzero if a required check fails. Passing output consists of `finalization_summary.json` and `FINALIZATION_AUDIT.md`. It performs no model inference or policy update. It cannot itself establish publication readiness.
