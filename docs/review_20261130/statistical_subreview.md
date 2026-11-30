# Independent statistical implementation review

Reviewed 30 November 2026. Source directory `/workspace/scratch/7085a0646705/working/rlvr-recovery-followup`. This review made no model calls and changed no scientific source, protocol, run record, or endpoint.

## Finding

No computational error was identified in the prespecified joint question bootstrap, exact McNemar calculation, or Holm adjustment in `scripts/analyze_confirmatory_primary.py`. The implementation agrees with the frozen `docs/T4_RECOVERY_PROTOCOL.md` on 2,048 common questions, three fixed seed columns, 19,999 resamples, PCG64 seed 87103265, linear quantiles, and one primary addition contrast at external round 65.

All three protocol-bound dependency hashes matched the local source. The protocol and frozen copy both have SHA-256 `f3b5f07f6e548e3660b8a1441f508a1e5a106ee131e920b0ae189a96e585c6ee`.

## Independent numerical checks

- Compared the exact McNemar implementation with a direct binomial-tail sum for all 256 pairs `(b,c)` in 0 through 15. No discrepancy above 1e-13.
- The Hoeffding half-width is 6.002017445749504 percentage points for 2,048 questions, as stated approximately in the protocol.
- With zero discordance in one seed, the one-sided 95% upper bound is 0.14616905873806327 percent.
- Holm adjustment of p values 0.04, 0.01 and 0.03 returns 0.06, 0.03 and 0.06 in original order.

These checks use arithmetic inputs, not empirical model evidence.

## Interpretation limits already handled correctly

1. Resampling the mean seed difference per question preserves the complete cross-seed vector algebraically. It does not count 6,144 seed-question rows as independent data.
2. Intervals condition on these three trained policy pairs. They cannot support generality over training seeds, models, fault families, or task domains.
3. The bootstrap is an approximation to the generator distribution. Unique unordered operand pairs are sampled without replacement across splits; the protocol acknowledges an independent-question approximation. No finite-sample coverage guarantee is justified for the percentile interval.
4. The distribution-free bound relies on independent question sampling and should retain the term sensitivity interval. It is not proof of an across-seed effect.
5. Holm correction applies only to the three secondary addition McNemar tests. Primary confidence interval, subtraction, diagnostic metrics and supporting contrasts do not share a global multiplicity claim.
6. A zero-width bootstrap interval can result from exact seedwise cancellation. The code distinguishes cancellation from zero individual-seed discordance and retains a nonzero sensitivity interval.
7. Higher rollback endpoint accuracy after equal rollout rounds is not automatically recovery or an equal-compute advantage. Rollback replays a shorter retained clean trajectory, and all incurred and discarded computation requires reporting.
8. Numeric correctness relaxes the answer marker but still requires an exact parseable final numeric line without truncation. It is not unrestricted semantic correctness.

## Reporting correction

Both the frozen T4 protocol and `recovery_diagnostics` require THREE consecutive scheduled checks. An interim report describing two checks is a reporting error, not a protocol amendment. Correct prose without changing the frozen code. The current all-seed discovery gate cannot pass if any seed has a clean-minus-faulty full-test gap at or below five points; recovery time then remains not assessed rather than a numerical estimate or a censored failure to recover.

## Required final readout

Once all three seeds and all five branches finish, run the unchanged bound analyzer. Report the primary point estimate, both arm accuracies, question-bootstrap interval, 6.002-point sensitivity interval, all three seed-specific effects, exact discordance tables and secondary Holm results. Report whether the confidence conclusions differ between the two intervals, and keep any null or adverse finding. Add run-specific exposure, random assignment, competence retention, cost and replay audits outside the immutable input directories.
