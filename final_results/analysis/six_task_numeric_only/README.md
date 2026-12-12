# Strict and numeric accuracy on six arithmetic tasks

**Figure.** The 0.5B arithmetic panel uses 128 shared questions per task and three fixed histories. Each cell summarizes 384 responses. The first four tasks have identical strict and numeric accuracy. In the last two rows, the blue bar gives strict accuracy and the full length of the colored bar gives numeric accuracy. Orange marks exact numeric answers that fail the format check. The two rollback columns refer to the training rounds retained by the policy. Rollback at 35 retained rounds has the same post-correction budget as continuation. Rollback at 95 requires 60 more rounds. The separate 2,048-question endpoint does not contribute to this panel.

## What the scores measure

Strict scoring requires both the correct numerical value and the specified final-answer format. Numeric scoring accepts an exact untruncated value in a recognized numeric final line even when it lacks the required marker. All 1,920 larger-number responses omit the marker and 1,413 have the correct value. All 1,920 copies have the correct value and only 188 use the required format. Among 1,920 two-step replies, 18 format failures occur on numerically incorrect answers. Strict and numeric accuracies therefore still agree for that task. No response in these 11,520 observations was truncated. Copying measures numerical equality, so it does not require preserving trailing zeroes.

The addition totals are 339, 293, 340, 336 and 337 correct of 384 in the order shown. Subtraction totals are 361, 360, 362, 362 and 364. Multiplication has three correct per column. The two-step task computes (a + b) − c. Low arithmetic baseline accuracy or high format failure can make a transfer comparison uninformative. These are descriptive contrasts without equivalence or generalization claims.

## Reproduction

Use Python with Matplotlib, PyMuPDF and Pillow. The standalone command `python -B panel.py` uses the checked file `diagnostic_flags.csv.gz` and its SHA-256 in `verification.json`. It prints all task totals, writes exact counts and rates in `numeric_and_strict.csv` and draws all formats. The PDF is vector, the SVG retains editable text and the PNG is 300 dpi. The two paths were checked for identical figure and aggregate CSV bytes in the original software environment. Version and font changes can alter graphic files.

The original full recheck uses `python -B panel.py --from-archive` with the source tree intact. It requires the independently verified archive under `../verified_exports/retained/`, the successful receipt under `../completed_retained_independent_20261211/`, and the panel check under `../six_task_figures_completed/`. It checks response identities, common prompts, coverage, recorded scores and truncation against all relevant original cells. The full recheck also exports the compressed response flags and history counts. This script does not call a model or recompute inferential tests.

Clean, continuation and both rollback policies come from the attached evaluation. The uncorrected comparator comes from the saved evaluation on the identical panel. All five columns share identical prompt IDs and tokens. Earlier duplicate evaluations of clean, continuation and rollback at depth 35 are excluded. The upstream duplicate audit recorded zero response differences for those nine repeated policies.
