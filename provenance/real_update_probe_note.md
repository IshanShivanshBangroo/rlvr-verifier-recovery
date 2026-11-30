# Optimizer setting in the completed real-update probe

The completed implementation and memory probe at
`results/integration/qwen_real_update_20261130T000627Z` used AdamW's default
`weight_decay=0.01`. Its saved source omits that argument, and its saved optimizer
parameter group confirms the value `0.01`. The experiment runner
explicitly uses `weight_decay=0`, so this probe was not an exact optimizer match
to the benchmark and development experiments.

The probe still records a real update of the pinned Qwen2.5-0.5B-Instruct model:
eight naturally sampled responses received six correct rewards and two zero
rewards from the exact evaluator, and the update had a finite, nonzero gradient
norm. Its measured memory and timing describe that probe's settings only.

The reported 96 changed adapter tensors and 540,672 changed elements include
AdamW's decoupled weight decay. They must not be interpreted as 96 tensors with
nonzero policy gradients. With the initial zero LoRA B factors, the first update
can change LoRA A through weight decay even when its policy gradient is zero;
the B factors can change through the policy gradient. Tensor changes alone do
not separate those contributions.

The probe is an implementation and memory check on a selected development
question, not evidence of recovery or an unbiased capability estimate. Its
records, source snapshot, checkpoint, and checksums remain unchanged. The
current `scripts/check_real_update.py` now explicitly sets and records
`weight_decay=0.0` for future probes to match the experiment runner. This edit
does not change the completed probe's settings or results.
