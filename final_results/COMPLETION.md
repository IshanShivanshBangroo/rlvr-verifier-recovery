# Completion of the final-report experiments

Every experiment reported in the final report is complete. This record covers those experiments and their public analysis. Proposed studies beyond the report are future work.

| Component | Completed scope | Public evidence |
|---|---|---|
| Original 0.5B correction study | Three histories; 61,440 saved evaluation responses | [Response extract](analysis/inputs/early.csv.gz), [endpoint tests](analysis/tables/early/per_seed_endpoint_tests.csv) |
| Later 0.5B correction study | Three histories; 147,456 saved evaluation responses | [Response extract](analysis/inputs/late.csv.gz), [comparison tables](analysis/figures_late_final/) |
| 0.5B optimizer comparison | Five arms in three histories; 450 repair rounds; 46,080 evaluation responses | [Response extract](analysis/inputs/reset_05B.csv.gz), [results](analysis/tables/reset_05B/) |
| 1.5B optimizer comparison | Five arms in three histories; 450 repair rounds; 46,080 evaluation responses | [Response extract](analysis/inputs/reset_15B.csv.gz), [results](analysis/tables/reset_15B/) |
| 1.5B counter control | Two additional arms in three histories; 180 repair rounds; 18,432 evaluation responses | [Response extract](analysis/inputs/counter.csv.gz), [control analysis](analysis/figures_counter_detail/) |
| Fresh 1.5B endpoint | Six final policies; 8,192 new questions; 384 blocks; 49,152 evaluation responses | [Response extract](analysis/fresh/responses.csv.gz), [paired differences](analysis/fresh/question_deltas.csv), [result](analysis/fresh/contrast.csv) |
| Matched retained-training extension | Three rollback extensions; 60 additional rounds per history; 180 additional rounds total | [Matched-depth contrasts](analysis/retained_accounting/contrasts.csv), [paired question vectors](analysis/retained_accounting/question_vectors.csv), [work totals](analysis/retained_accounting/costs.csv) |
| Reward-signal analysis | 23,040 saved training responses across both model sizes | [Response records](analysis/coefficient_diagnostic/fixed_records.json.gz), [eligibility counts](analysis/coefficient_diagnostic/eligibility.csv) |
| Six-task arithmetic check | Six tasks; strict and numeric scoring | [Scoring flags](analysis/six_task_numeric_only/diagnostic_flags.csv.gz), [task totals](analysis/six_task_numeric_only/task_totals.csv) |

## What the results establish

The original full-reset versus retention endpoint intervals include zero at both model sizes. Those completed comparisons remain inconclusive for a positive final-accuracy difference on the original 512-question panel.

The 1.5B counter control found that clearing both moments with restarted counters improved average repair accuracy after faulty training by 1.324 percentage points. Its benefit exceeded the benefit after clean training by 1.389 points, with a paired 95% interval of [0.770, 2.040].

The separate fresh 1.5B endpoint evaluation found 62 additional correct answers across 24,576 paired policy comparisons. Full reset minus retention was 0.252 percentage points, with a paired 95% interval of [0.081, 0.419]. One history declined. This endpoint changes both moments and counters.

For the later 0.5B correction, rollback restored accuracy immediately, while continuation finished ahead after 30 additional rounds. Matching retained training required 60 more rollback rounds per history and left the final difference uncertain on a separate question set.

All intervals condition on three training histories per size. These are limits on generalization and interpretation of completed experiments. The public notebook reproduces the saved-data analysis, including the original inconclusive outcomes, and rebuilds all seven figures.
