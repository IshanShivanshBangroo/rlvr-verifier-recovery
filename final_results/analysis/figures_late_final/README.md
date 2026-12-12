# Late correction in the 0.5B model

The figure uses the completed late follow-up. The selection of round 65 followed inspection of the original experiment. The subsequent question set and analysis were fixed before collecting the new responses. These are the same three source histories as in the original experiment.

## Suggested caption

Late correction at 0.5B. Rollback led immediately after restoration and over the weighted repair window in all three histories. Continuation finished ahead in each history. The diamond marks the primary endpoint. The 95% intervals resample 2,048 paired questions conditional on these histories. Positive values favor rollback.

## Reading the panels

- A shows mean strict addition accuracy. Lines join the four scheduled evaluations. At round 30, clean and continuation means overlap visually at 92.497% and 92.529%. The never-corrected branch appears in the source table for reference.
- B reports rollback minus continuation in percentage points. The frozen analysis defines the window comparison as a difference in deficits below clean. Subtracting the two deficits cancels the common clean branch. Reversing the sign of that contrast and reversing its interval endpoints gives the equivalent accuracy comparison shown here. Round 30 is primary. The immediate contrast is diagnostic and the weighted average is secondary. These are pointwise paired-question bootstrap intervals from 19,999 draws using seed 2026120101. All three corresponding Hoeffding sensitivity intervals include zero.
- C shows every history. Color indicates direction only. The mean row has darker shading to separate it from the individual histories. The normalized trapezoidal weights at rounds 0, 10, 20 and 30 are 1/6, 1/3, 1/3 and 1/6. Immediate restoration contributes 1.519 of the 2.751 points in the average advantage. Comparisons use 30 additional rounds for both actions. At the endpoint, rollback retains 35 rounds and continuation retains 95.

## Reproduction

Use `python render_late.py` with NumPy, Matplotlib, Pillow and PyMuPDF installed. This reads the two pinned analysis tables and the independent audit receipt in `inputs/`. The included render also used `--raw-root current_evidence/original_late_verified/late/run` from the project root to check all 48 addition cells against hash-bound records. Raw responses remain in their private archive. The independent audit separately rescored their text.

The two outputs named `late_repair_6p5in` are a vector PDF and a 300 dpi PNG. Each is 6.5 by 4.7 inches. The rendered PDF and downsampled PNG were visually inspected. Full precision appears in `late_points.csv` and `late_intervals.csv`. The verification file records source and figure hashes.
