# Completed-run audit and reporting

These tools are a post-launch supplement for run `20261130T053915Z-research-4cdace5f`. They do not modify the frozen training, questions, seeds, gates, or primary analysis. They make no model calls.

Run the pipeline in the same recorded Python runtime after the original notebook monitor has finished training, both frozen analyses, and its verified full-evidence export.

```bash
python run_completion_pipeline.py \
  --project-root /content/rlvr-recovery-followup \
  --run /content/rlvr-recovery-followup/results/research_t4/20261130T053915Z-research-4cdace5f \
  --drive-project /content/drive/MyDrive/RLVR_Verifier_Recovery \
  --out /content/rlvr-finalization-output-20261130
```

The output directory must be new. Do not run the training launch again or start a second writer. A failed pipeline records its error and leaves its output for inspection. A correction should use a new output directory and preserve the earlier failure.

The pipeline requires all three seeds and five conditions, verifies the frozen analyses, checks three complete replay states, independently reconstructs the screening cohort and random assignments, checks raw predictions and rollouts, and counts actual computation without repeated evaluation durations. It creates a report, tables, figures, an archive, and a readback-verified receipt. The large raw study archive remains a separately hash-linked file. A PDF is created if ReportLab is installed; the standalone HTML is always available when reporting succeeds.

Recovery requires three consecutive eligible scheduled checks at or above clean accuracy minus five percentage points. Since seed 1173 fails the required discovery gate, recovery time must remain not assessed. The fixed final rollback-minus-continuation endpoint is still reported with its frozen conditional question-level uncertainty. A null or negative result is retained.

The software tests use constructed fixtures. They do not generate research evidence or certify publication readiness. The report distinguishes qualification, completed research, and limitations. Authorship attribution does not supply an unverified statement of individual contributions.

```bash
python -m unittest discover -s . -p 'test_*.py'
```

Dependencies are the existing study environment, including NumPy, SciPy, PyTorch and Matplotlib. ReportLab is optional for PDF rendering. Do not replace the active GPU installation to run these tools.
