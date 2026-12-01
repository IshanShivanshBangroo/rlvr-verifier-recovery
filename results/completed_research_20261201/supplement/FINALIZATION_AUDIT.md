# Completed-study supplemental audit



Run `20261130T053915Z-research-4cdace5f`. Supplemental audit passed.



Frozen primary result 0.1465 percentage points, rollback minus continuation.



| Seed | False rewards | Affected questions | Random choice batches | Different assignments | Screened cohort | Discovery clean minus faulty |

|---:|---:|---:|---:|---:|---:|---:|

| 1173 | 98 | 23 | 7 | 5 | 106 | 2.197 pp |

| 1271 | 81 | 22 | 11 | 10 | 104 | 1.172 pp |

| 1379 | 100 | 28 | 10 | 8 | 105 | 1.709 pp |



The frozen recovery criterion requires three consecutive scheduled checks. Discovery-gate permission to assess recovery time is False.



Supplemental intervals and tests are exploratory and pointwise, without multiplicity correction. The frozen primary analysis and its three-test Holm family are unchanged.

Diagnostic gates never remove a seed or question and never suppress the primary endpoint.

Random count matching holds within each random batch's own counterfactual; systematic and random trajectories need not have equal realized exposure.

Exact replay is a reproducibility property, not evidence that rollback improves accuracy.

If the discovery gate fails, recovery time remains unassigned. A primary endpoint comparison can still be reported.

Checkpoint hashes and saved-record checks do not constitute external attestation.



Segment rows count directly executed work; do not sum inherited prefixes repeatedly.

Continue and rollback both incur clean prefix plus faulty window plus 30 new rounds. Rollback discards the faulty state but cannot erase its incurred computation.

Random and clean execute 60 branch rounds; repair strategies execute 30. Compare post-discovery work separately when interpreting efficiency.

Evaluation seconds are deduplicated by branch and round because each task/cohort summary repeats the same total duration.

Branch loop elapsed times overlap training and scheduled evaluation time. Do not sum those with component times.

Restore time is reported separately; no equal-token, equal-update, or equal-wall-time advantage is inferred.

