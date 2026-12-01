# Final results audit

Audited on 1 December 2026 against `verified_analysis`, without editing the evidence or rerunning training. Run `20261130T053915Z-research-4cdace5f` completed at 3.29.04 am Eastern on 1 December. This audit independently checks the saved package, tables and recorded audit outcomes. It does not repeat model inference or directly inspect the separate raw-evidence archive.

## Completion and integrity

- All 62 manifest-listed files match their recorded byte lengths and SHA-256 hashes. The downloaded analysis archive also matches its expected 1,890,616 bytes and hash `7899ee8d0ec7beff0415cc472ce133952ec7b5481db9d4b0a8e5e2dcd752f759`.
- All three seeds, 1173, 1271 and 1379, have all five branches completed, giving 15 completed seed-branch combinations.
- The endpoint table has exactly 30 unique seed-branch-task combinations. Every combination contains 2,048 questions, giving 61,440 endpoint response records.
- All 24 recorded trajectory checks passed, including the full checkpoint inventory, training rounds, evaluation schedule, held-out question coverage and duplicate-record checks.
- The recorded independent scoring audit passed on 440,805 saved records with zero errors. These comprise 390,693 evaluation records, 47,040 training response records and 3,072 screening records. The 61,440 endpoint records are a subset and must not be added to that total.
- All three saved-state replay checks have status `pass` and core-state equality. The supplemental audit has status `passed`. Its `random_assignment_replay.status` is exactly `passed` for each seed, with 30 batches reconstructed per seed. This was checked directly, rather than inferred from the overall status.
- The report receipt reports completion, all required audits passed and successful PDF creation. Before/after input inventories are byte-identical.

## Exact primary result

The primary contrast is strict addition accuracy for rollback minus corrected continuation at external round 65. Equal weighting of the three fixed seeds gives rollback 5,619/6,144 or 91.455078125%, and continuation 5,610/6,144 or 91.30859375%. These counts reproduce the exact mean difference of 3/2,048, or **0.146484375 percentage points**.

| Quantity | Exact saved value in percentage points |
| --- | --- |
| Conditional paired-question bootstrap 95% interval | [-0.45572916666666663, 0.7486979166666666] |
| Hoeffding 95% sensitivity interval | [-5.855533070749504, 6.148501820749504] |
| Unclipped Hoeffding half-width | 6.002017445749504 |

The half-width was independently recomputed as `100 * sqrt(2 * ln(40) / 2048)`. The bootstrap uses 19,999 resamples with seed 87103265. Its sampling unit is the shared question identity, preserving the three-seed vector. There are 2,048 sampling units, rather than 6,144 independent observations. Its uncertainty concerns question sampling conditional on these trained policies.

| Seed | Rollback correct | Continuation correct | Difference in pp | Holm-adjusted addition p |
| --- | --- | --- | --- | --- |
| 1173 | 1,868 | 1,874 | -0.29296875 | 1.0 |
| 1271 | 1,873 | 1,865 | 0.390625 | 1.0 |
| 1379 | 1,878 | 1,871 | 0.341796875 | 1.0 |

Both primary intervals include zero. Neither superiority nor equivalence is established.

## Discovery and recovery limits

| Seed | Clean minus faulty at discovery in pp | Deficit above 5 pp | Random assignment replay | Informative random-control diagnostic |
| --- | --- | --- | --- | --- |
| 1173 | 2.197265625 | False | Passed, 30 batches | False |
| 1271 | 1.171875 | False | Passed, 30 batches | True |
| 1379 | 1.708984375 | False | Passed, 30 batches | True |

All three discovery deficits fall below the frozen eligibility threshold. Therefore all six continuation/rollback recovery-time entries correctly remain `not_assessed`. No recovery onset or confirmation time may be assigned. This is a scientific limitation of the completed experiment, not missing execution or a censored recovery failure. The operational rule requires three consecutive scheduled checks when eligible.

Seed 1173 has seven random batches with a nontrivial assignment choice, below the diagnostic requirement of eight. Its random assignments still replay correctly. Keep this seed and its results in the report. Do not describe all scientific diagnostics as passing merely because execution and integrity audits passed.

## Claim constraints and issues

The saved report's numerical claims agree with the checked tables and JSON records. No missing planned endpoint or numerical contradiction was found. Its phrase that the discovery deficit was not observed in every seed is true, but the more precise statement is that **none of the three seeds met the required deficit**.

Complete-state replay is a reproducibility result. It does not establish a recovery benefit. Rollback changes model, optimizer, scheduler, random state and data position together, and retains fewer clean training rounds than the full clean control. Equal rollout rounds do not establish equal token counts, optimizer updates, wall time or monetary cost. Subtraction, screening, other contrasts and trajectory intervals remain exploratory. Results do not establish a broad effect across models or training seeds.

Primary sources within the package are `frozen_analyses/primary/primary_analysis.json`, `frozen_analyses/trajectory/audit.json`, `supplement/finalization_summary.json`, the three `replay/seed_*.json` records, and `report/endpoint_counts_and_rates.csv`.
