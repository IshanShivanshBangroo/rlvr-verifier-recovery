# Recovery on 1.5B decimal addition

## Figure and data

Place `counter_detail_6p5in.pdf` at 6.5 × 5.05 inches. The matching PNG is 1950 × 1515 pixels at 300 dpi. The SVG keeps text editable. The smaller `readability.png` is a 140 dpi proof rendered from the PDF.

**Suggested caption.** Each point averages the same 512 questions across three fixed histories. Clearing both moments with counters reset yielded 31, 22 and 16 net additional correct predictions after faulty training at rounds 10, 20 and 30. The corresponding clean differences were 0, −3 and 0. The diamond marks the primary time-averaged interaction. Bars give paired-question 95% bootstrap intervals conditional on the histories. Round 30 is secondary.

* `round_summary.csv` gives exact counts and rates. Each arm, condition and round comprises 1,536 predictions on 512 questions. A net count subtracts the number correct after resetting counters alone from the number correct after resetting both counters and moments. A negative value denotes fewer correct predictions. The interaction subtracts the clean net count from the faulty net count. The suffix `_pp` denotes percentage points.
* `history_summary.csv` gives counts and contrasts by source history. Each count has denominator 512. The suffixes keep, counter and reset denote retaining all Adam state, resetting just the counters, and resetting counters plus both moments.
* `plotted_intervals.csv` copies the four rows in panel D directly from the completed analysis. The archive reports 19,999 paired-question bootstrap draws. Histories, continuations and the observed schedule stay fixed. The intervals quantify sampling of questions only.
* `raw_validation.json` records the source hashes, checks and original output hashes. Regeneration may change file hashes because of timestamps or SVG object identifiers.

Rounds 0, 10, 20 and 30 carry trapezoidal weights 1/6, 1/3, 1/3 and 1/6. Round 0 is the shared checkpoint within each training condition. The observed interaction was +1.389 percentage points on average over the recovery window (95% CI 0.770 to 2.040). The round-30 estimate was +1.042 points (95% CI −0.065 to 2.148). The earlier separation is descriptive. This comparison addresses joint moment clearing when both arms reset their counters. It cannot attribute the effect to a single moment.

## Rebuild

Run the following command in this folder.

```
python render_counter_detail.py
```

The script uses audited tables in `inputs/`. It checks all 72 addition cells, verifies the 48 shared parent cells, and reconciles the 18 aggregate and 54 per-history contrasts. It uses the archived interval bounds without running new tests.

The original verification also checked all 36,864 included evaluation records against the tables, matched question IDs, and checked baseline correctness for each question. To repeat this step with the separate private evaluation files, run the command below, replacing the path with the export directory containing both `counter` and `parent` subdirectories.

```
python render_counter_detail.py --raw-root /path/to/completed_counter_independent_20261211/export
```

Source files come from `completed_counter_independent_20261211/`. The audit receipt is `AUDIT_COMPLETE.json`. The three counter tables are from `export/counter/analysis/`. The file `parent_accuracy.csv` is a copy of `export/parent/analysis/accuracy.csv`. Only decimal addition and the three optimizer choices in the figure enter these calculations.

The rendering environment used Python 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8, PyMuPDF 1.26.6 and Pillow 13.0.0.
