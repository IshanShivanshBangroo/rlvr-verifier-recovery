# Where the 1.5B interaction comes from

This exploratory analysis partitions the existing decimal-addition contrast by paired correctness **before** recovery. No additional model calls or inferential tests were made. The question set contains 512 items reused across three fixed histories, giving 1,536 question–history pairs. A question can fall into different groups across histories.

## Main reading

At round 30 after faulty training, full reset recorded 27 wins and 11 losses against resetting the counters alone. Every win came from a pair that was wrong under the faulty source and correct under the clean source at round 0. Every loss came from the reverse group. The two groups had 104 pairs covering 56 questions and 27 pairs covering 12 questions respectively. Their opposite signs at round 30 appear in all three histories. Across the 26 pairs where both sources began wrong, both optimizer choices remained wrong at every observed follow-up after faulty training.

The observed +16 net difference at round 30 therefore conceals opposing changes. Across the recovery window, the first group contributed +1.606 percentage points to the interaction and the reverse group contributed −0.304. These columns describe contributions to a total, rather than success rates within groups. The groups require both observed source branches. The analysis cannot establish a causal mechanism, an intervention rule for an unseen history or a population effect.

## Exact accounting

The first letter gives faulty-source correctness and the second gives clean-source correctness. W means wrong and C means correct. At each round a gain means only full reset was correct, and a loss means only the counter reset was correct. Net counts subtract losses from gains at that round. They compare two arms at one time. They do not measure changes from an earlier round.

| Group | Pairs | Faulty net at 10, 20, 30 | Clean net at 10, 20, 30 | Faulty pp | Clean pp | Interaction pp |
|---|---:|---:|---:|---:|---:|---:|
| WC | 104 | +33, +28, +27 | +2, 0, −3 | +1.617 | +0.011 | +1.606 |
| CW | 27 | −5, −6, −11 | −2, −2, +3 | −0.358 | −0.054 | −0.304 |
| WW | 26 | 0, 0, 0 | 0, −1, −1 | 0.000 | −0.033 | +0.033 |
| CC | 1,379 | +3, 0, 0 | 0, 0, +1 | +0.065 | +0.011 | +0.054 |
| All | 1,536 | +31, +22, +16 | 0, −3, 0 | +1.324 | −0.065 | +1.389 |

Round 0 contributes zero. For each source and each group, the pooled window contribution in percentage points is

    100 × (net_0 + 2 × net_10 + 2 × net_20 + net_30) / (6 × 1,536).

The interaction subtracts the clean contribution from the faulty contribution. The exact weighted numerators sum to 122 for faulty and −6 for clean. Their difference is 128, so the overall interaction is 100 × 128 / 9,216 = 1.388889 percentage points. Small discrepancies in displayed sums reflect rounding. The direct within-history version uses 512 in place of 1,536. Tables supply both denominators.

## Files

* `initial_state_6p5in.pdf` is a 6.5 × 2.55 inch vector figure. The PNG is 300 dpi, the editable SVG keeps text, and `proof.png` is the PDF rendered at 140 dpi.
* `pooled_summary.csv` contains the pooled plot values, including exact clean and faulty net counts and unique question counts. Unique question counts need not sum across groups.
* `round_counts.csv` lists counts by history, group and round. Each source has both right, both wrong, gains, losses and net counts. Window contributions already include the trapezoidal round weight.
* `window_decomposition.csv` gives all four groups plus totals for each of three histories and for the pooled analysis. Columns ending in `_contribution_pp` use the row's history denominator. Those ending in `_pooled_contribution_pp` always use 1,536 pairs so the three history rows add to the pooled value. The weighted numerators are integers with a common factor of six in the denominator.
* `inputs/paired_correct.csv` is a compact binary representation of the 36,864 evaluated answers, grouped into 1,536 rows. The fields identify the source, optimizer arm and round. Keep retains all state, counter resets counters only, and reset clears both moments and counters.
* `raw_validation.json` records all source and table hashes and the raw checks. The accompanying audited summaries come from `completed_counter_independent_20261211/export/counter/analysis/` and the independent audit receipt from the enclosing project folder.

## Reproduce

Run the following from this directory using Python 3.12 with Matplotlib and PyMuPDF. The accounting script itself needs only the Python standard library.

```
python initial_state.py
python render_initial.py
```

To verify the original decodes again, supply the private export folder containing the counter and parent subdirectories.

```
python initial_state.py --raw-root /path/to/completed_counter_independent_20261211/export
python render_initial.py
```

The original raw check compared all fields except the branch name for each starting triplet of keep, counter and reset decodes, including text and output token IDs. All 3,072 triplets matched exactly within source, question and history. The check also matched input tokens, prompt, operands and target by question, recomputed every included score from the numerical response and exact operand sum, and matched 72 accuracy cells and 36 contrast summaries to the audit. The plot checks for text overlap, out-of-bounds text, output width and raster embedding.
