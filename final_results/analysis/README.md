# Verifier correction in RLVR

Analysis supplement for IST 597-002, Ishan Shivansh Bangroo.

## Reproduce the estimates

From the unpacked folder, use Python 3.12 with the packages in requirements.txt. Only NumPy is required for the numerical checks. Creating figures also uses Matplotlib, PyMuPDF and Pillow. The tested versions are listed in requirements.txt.

```bash
python -m pip install -r requirements.txt
python -B run_checks.py
python -B run_checks.py --plots rebuilt
```

The last command includes the numerical checks and writes vector PDFs to a new directory. Use a new destination each time. The scripts verify SHA-256 checksums before processing and work in a temporary copy. They do not need a GPU, network access after installation, or model credentials. PDF metadata can differ across machines.

## What the checks establish

Across the five original extracts and the separate fresh follow-up the scripts rescore 368,640 evaluation responses. The file recompute.py rescores 319,488 evaluation responses from their saved text and the integer operands in inputs/. It checks the exact decimal result, answer marker, truncation, question identity and paired coverage. The five extracts preserve the two operands in cents, final text, truncation, recorded strict score, question, history, branch, task and round. The extraction process matched 15 original evaluation-file digests to the independent checks. See inputs/raw_input_sha256.csv for the original file hashes and selected row counts.

| Extract | Records | Study | Recomputed estimates with paired intervals |
|---|---:|---|---:|
| early | 61,440 | 0.5B, round 65 test endpoints after correction at 35 | 10 |
| late | 147,456 | 0.5B, correction at 65 with 30 more rounds | 20 |
| reset_05B | 46,080 | 0.5B, five optimizer or rewind conditions | 20 |
| reset_15B | 46,080 | 1.5B, five optimizer or rewind conditions | 20 |
| counter | 18,432 | 1.5B, two additional counter-reset conditions | 30 |

Each of these 100 differences is checked against its archived value and both bounds of its paired-question bootstrap interval, with tolerance 1e−10 percentage points. The programs resample whole question vectors within a task, preserving shared histories and checkpoints. The late study uses multinomial weights. The others use sampled indices. All use 19,999 PCG64 draws and linear percentiles. The time average weights rounds 0, 10, 20 and 30 in the ratio 1, 2, 2 and 1. For late rollback, the source table gives a difference in deficits below clean accuracy. Changing to the accuracy difference reverses the sign and the order of the interval bounds.

The counter comparison reuses the four keep and full-reset arms in reset_15B. The rewind arm is excluded from the counter effects. Recorded response counts do not count independent training replications. All intervals condition on the three histories at a given model size. Secondary effects and sensitivity calculations require separate interpretation.

The file verify_extra.py reconstructs both families of three exact McNemar tests from the early and late paired responses and applies Holm adjustment separately within each family. It verifies the identities of all 1,080 optimizer repair rounds and the totals for updates, skips, generated tokens and recorded seconds.

## Find the supporting evidence

| Folder | Contents |
|---|---|
| budget_effect | Post-discovery work, equal-round and matched-depth comparisons |
| clock_check | First successful update and Adam prefactors for each 1.5B history and source |
| coefficient_diagnostic | Saved training responses, update eligibility and the worked decimal example |
| original_final_accounting | Early endpoints, reliable items, false rewards and replay checks |
| figures_late_final | Equal additional rounds, accuracy trajectories and comparisons |
| retained_accounting | Matched-depth costs, paired question vectors and all seven recomputed contrasts |
| six_task_numeric_only | Six arithmetic tasks, exact number and strict format counts, compact response flags |
| figures_counter_detail | Optimizer trajectories, component comparisons and 30 contrast rows in inputs/contrasts.csv |
| figures_initial_state | Paired responses by correctness before repair, with both earlier conditions |
| counter_sensitivity | Leave-one-out results and alternate time weights for descriptive checks |
| original_source_disagreement | Reset versus retention paired vectors for both sizes |
| tables | Exact rates, contrast bounds, per-history estimates and starting optimizer step counts |
| audit and settings | Analysis receipts, experiment settings and optimizer state checks |
| references | BibTeX records, keys and source checks. The index follows the 42 citation numbers in the conference report. |

The compact checks cover the report's central comparison, its source decomposition, equal-budget rollback, both original model sizes, the matched-depth accounting, and the diagnostic panels. The six-task check starts with verified strict and numeric flags. The retained-depth check starts with question vectors and work summaries. The clock check uses the six saved first-step rows to verify the bias-correction factors. The fixed-response analysis includes an additional 23,040 training responses. Its two scoring rules are applied to the same sampled responses.

Audit files with an extract suffix preserve the SHA-256 of the original metadata and omit local file locations or file lists. The complete late and optimizer comparison receipts are in the corresponding figure input folders. Source-use notes in individual folders include optional checks against larger private archives. Those paths, checkpoints, training logs and full raw archives are outside this compact package. The check_original.py script, retained_accounting/recheck.py and optional raw-data modes require those archives. Use run_checks.py above for the portable analysis. This package supports numerical verification and figure rebuilding. It does not retrain the models.

## Separate 1.5B endpoint follow-up

The fresh folder contains the six policies on 8,192 new questions. The run checks also rescore all 49,152 outputs, verify all 8,192 paired differences, reproduce the 19,999-draw interval and check its conservative bound. The two endpoint panels use different question sets and the same histories. No pooling or new training histories are involved. For the plot, the portable wrapper uses the audited paired vectors. The original rendering script also supports a separate archive-level recheck with private full exports.

The program history_omissions.py reproduces the last column of Table 4 from the three integer count differences in fresh/per_history.csv. The file fresh/leave_one_history_out.csv gives the retained counts, denominators and unrounded effects. These are sensitivity checks on the same policies.

## Match the vector figures to the paper

| Figure | Rebuilt file | File in the LaTeX project |
|---|---|---|
| 1 | counter_detail_6p5in.pdf | optimizer.pdf |
| 2 | initial_state_6p5in.pdf | sources.pdf |
| 3 | endpoint_panels.pdf | endpoint.pdf |
| 4 | late_repair_6p5in.pdf | rollback.pdf |
| 5 | six_task_numeric_6p5in.pdf | arithmetic.pdf |
| 6 | coefficient_diagnostic.pdf | advantage.pdf |
| 7 | budget.pdf | budget.pdf |
