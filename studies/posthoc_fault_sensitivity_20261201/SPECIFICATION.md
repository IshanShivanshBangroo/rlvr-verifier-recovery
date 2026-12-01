# Post-hoc numerical-rule sensitivity

Recorded 1 December 2026, after the main outputs and main results were available and before this sensitivity script was executed. This is an exploratory analysis of saved outputs. It is not a newly preregistered study and does not replace the original 10% underestimate rule.

Use all 1,280 saved responses from the sixteen-implementation, eighty-question main inference comparison. Keep the exact question set, strict final-answer marker, completion rule, and exclusions. Reconstruct references from integer-cent operands. Independently parse each final line using ordinary decimal notation and valid thousands grouping. Compare reconstructed scores with all saved strict and numerical scores before computing sensitivity.

For each width in {1%, 2.5%, 5%, 10%, 20%}, compute the following false-credit indicators on eligible incorrect answers, with signed relative error e = (prediction - reference)/abs(reference).

- Underestimate rule, -width <= e < 0.
- Overestimate rule, 0 < e <= width.
- Symmetric rule, 0 < abs(e) <= width.

Zero references remain exact-only. Correct rewards are preserved. No truncated, unparseable, or incorrectly marked output gains eligibility. The symmetric rule has twice the accepted relative-error width of either one-sided rule; its greater count is not evidence that it is intrinsically more harmful.

Report per-implementation counts and rates, descriptive collection totals, and examples of eligible errors. Collection totals are not 1,280 independent observations of a model population. No significance testing, confidence intervals, selective rule choice, model calls, or training updates are planned. Verify monotonicity across widths, under+over=symmetric for every width and implementation, and exact agreement of the 10% underestimate rule with the original eighteen events.

The purpose is to show how conclusions about observed false credit depend on the numerical acceptance region. Saved inference outputs cannot show the effect of changing a training reward or the superiority of a recovery strategy.
