# Completed late verifier-correction study

The final-report comparison is complete and independently audited. It uses the three original 0.5B histories, applies correction after 60 faulty rounds following five clean rounds, and compares continuation with restoring the full clean checkpoint.

After 30 new exact-feedback rounds, continuation achieved 92.529% strict addition accuracy and rollback achieved 90.902%. Rollback minus continuation was -1.628 percentage points, with a paired 95% interval of [-2.246, -1.025]. Rollback restored accuracy immediately and met the sustained proximity criterion in all three histories. Continuation met it in one history and achieved higher final accuracy in all three.

The later correction time was selected after observing the original experiment. The held-out question panel was fixed before this follow-up evaluation. Inference conditions on these three histories.

[Completed results and figures](../../final_results/) · [Public response evidence](../../final_results/analysis/inputs/late.csv.gz) · [Analysis and figures](../../final_results/analysis/figures_late_final/) · [Protocol](protocol.md)

Preparation and execution records are preserved in this directory. Their earlier status statements describe the study before completion.
