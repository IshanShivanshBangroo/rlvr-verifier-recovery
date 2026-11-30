# Endpoint sensitivity analysis

This supplementary analysis reuses the completed development run. It makes no model calls and does not change the original outputs or bootstrap estimates. The analysis was selected after seeing the results and is exploratory.

## Paired rollback-versus-continuation endpoints

Each count uses the same held-out problems evaluated under both branches; sample sizes are retained in the CSV. Branch-only means rollback correct and continuation wrong; reference-only means the reverse.

| Seed | Task | Both correct | Rollback only | Continue only | Both wrong | Exact two-sided p | Holm-adjusted p |
|---:|---|---:|---:|---:|---:|---:|---:|
| 20261201 | addition | 25 | 1 | 3 | 3 | 0.625 | 1.000 |
| 20261201 | subtraction | 27 | 2 | 0 | 3 | 0.500 | 1.000 |
| 20261202 | addition | 27 | 0 | 1 | 4 | 1.000 | 1.000 |
| 20261202 | subtraction | 28 | 1 | 1 | 2 | 1.000 | 1.000 |

The exact test is the binomial form of McNemar's test on discordant pairs. Its null is equal chances of either direction among discordant problems. None of the four rollback-versus-continuation comparisons rejects equal directional chances at the 5% level after Holm adjustment. No endpoint advantage is established by these tests. A failure to reject does not establish that the strategies are equivalent.

## Why a zero-width bootstrap interval is insufficient

For seed 20261201, addition, rollback versus clean has zero binary-correctness disagreements in 32 problems. Under an independent, identically distributed problem-sampling model, the exact one-sided 95% upper bound on the population disagreement probability is **8.937%**.

For seed 20261201, subtraction, rollback versus clean has zero binary-correctness disagreements in 32 problems. Under an independent, identically distributed problem-sampling model, the exact one-sided 95% upper bound on the population disagreement probability is **8.937%**.

The bound follows from `P(no disagreements) = (1-p)^n`, giving `p_upper = 1 - 0.05^(1/n)`. A paired bootstrap of a sample containing only zero differences always resamples zeros. Its zero-width interval therefore describes that empirical sample but supplies no new information about unobserved disagreements.

A bound above 5% does not meet the proposed five-percentage-point margin by this conservative disagreement criterion. At least 59 independent problems with zero disagreements would be needed just to lower this one-sided bound below 5%. That number is not a general power calculation, does not guarantee accuracy equivalence, and does not replace independent training seeds or the full recovery criterion.

## Consequences for the project

Complete paired records and successful independent rescoring strengthen the credibility of a development experiment. These tests alone cannot establish population equivalence, general recovery superiority, or absence of a verifier effect. A larger independent study should set its uncertainty target in advance and retain the same problem pairing across branches.

The CSV includes every final branch-versus-clean comparison as well as the four rollback-versus-continuation comparisons. Branch-versus-clean p values remain unadjusted and descriptive. Addition is the target task; subtraction remains a secondary spread measure. The post-hoc adjustment includes both tasks. The two seeds share the same problem set; no cross-seed pooling is performed. Source hashes, raw-file hashes and exact software versions are retained in the JSON record.
