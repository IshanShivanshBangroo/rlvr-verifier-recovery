# Development decisions

These decisions were made before a confirmatory study. The exploratory results remain available, including unsuccessful attempts.

| Decision | Evidence and consequence |
| --- | --- |
| Preserve the submitted pilot separately | The original archive has 1,024 actual responses. It supports offline scoring comparisons, not training or recovery claims. The original parser, outputs and hashes remain intact. |
| Test format compliance before training | The first Qwen calibration produced no strictly passing zero-shot outputs, while two fixed examples produced 51/64 strictly correct outputs. Formatting is a material confound and must be measured separately. |
| Keep an untrained-by-reward neighboring task | Subtraction is evaluated but receives no reward updates. A fixed subtraction example is present in the prompt, so the operation is not described as unseen. |
| Reject the 135M model as a main recovery setting | Its development responses contained no exact successes. It remains useful for testing the full branch and checkpoint machinery. |
| Match calibration and training decoding | An early Qwen calibration inherited a model generation default with repetition penalty 1.1. A separate calibration uses the trainer's explicit unrestricted temperature-one sampling. Both attempts and the difference are retained. |
| Use exact arithmetic for the fault boundary | A boundary test exposed rounding in a long decimal subtraction. Rational arithmetic now implements the comparison without rounding. |
| Use compact full-state LoRA checkpoints | Full frozen base weights are identified by revision, configuration and byte-level fingerprint. Trainable weights, buffers, optimizer, scheduler, RNG states and cursors are saved. Restoring a mismatched base is rejected. |
| Retain the interrupted Qwen benchmark | The first attempt ended with exit code 137 after three completed rounds. This is consistent with a host kill; memory exhaustion is suspected, not established. It is not counted as a completed benchmark. |
| Keep budgets explicit | The primary allocation is rollout rounds. Actual optimizer updates, generated tokens and time are separately reported because they can differ across branches. |

Before freezing a confirmatory configuration, record the chosen settings, development evidence, protocol hash and remaining limitations. Do not change the held-out configuration to obtain a preferred result.

## Matched calibration finding

Under explicit temperature-one, unrestricted sampling, Qwen2.5-0.5B produced 106/128 exact responses (82.81%) and 121/128 format-compliant responses (94.53%). Of 15 parsed, non-truncated numerical errors, 13 were overestimates and two were underestimates accepted by the fault. Both accepted errors came from one problem. These 32 development problems are not an independent test set. The run fails the currently proposed 95% format and eight-false-positive gates; it does not justify automatic confirmatory execution. The existing underestimate fault remains unchanged. An alternative fault direction would be a separate, explicitly documented development experiment.

## Planned CPU development comparison

Before inspecting its held-out outputs, the small CPU configuration fixes two seeds, all five branches, two clean rounds, twelve faulty rounds and twelve post-discovery rounds, with four responses for each of two prompts per round. It evaluates the same 32 addition and 32 subtraction problems for every branch, every six post-discovery rounds. Generation batches of four are used for efficiency; update microbatches remain one with activation checkpointing. This is an exploratory feasibility comparison, not a five-point equivalence study. Its finite sample and short fault exposure may leave the primary question unresolved. All branches and both seeds will be reported.

## Completed CPU benchmark

The retry completed 50 rollout rounds and 14 optimizer updates in 648.1 seconds, with peak process RSS 3.115 GiB. The eight faulty rounds awarded zero false rewards. Although addition changed from 8/8 to 7/8 on this small evaluation set, this cannot be attributed to verifier corruption: the intended false-reward intervention never occurred, and the benchmark has no clean comparison branch. Subtraction stayed at 8/8. All 24 saved-record audit checks passed. The next two-seed run is a controlled exploratory comparison and will report actual exposure rather than assuming it.

## Random-control interpretation after the first development seed

Seed 20261201 completed twelve random-mode fault batches. Eight had K=0 and four had K=E>0, with positive K values 1, 1, 3 and 3. Here E counts eligible wrong responses and K counts systematic false positives on that batch. There was no batch with 0<K<E, so every assigned false-reward set necessarily matched the systematic set. This is a development finding, not a changed training condition. The ongoing run stays unchanged. Its first seed cannot identify a distinct error-placement effect; the analysis reports randomization opportunities and actual assignment differences for both seeds.

## Completed two-seed comparison

All 196 executed rounds and all ten final branch endpoints completed, with 108 actual optimizer updates. The shared fault window assigned eight false rewards per seed. Neither seed showed an addition deficit against clean at discovery, and every primary final rollback-minus-continuation bootstrap interval included zero. Recovery time remains unassessed. Seed 20261202 offered one random-placement choice; the other 23 random batches across both seeds were forced. This completes the fixed exploratory matrix without establishing the planned confirmatory effect. Full counts and intervals are in [RESULTS.md](RESULTS.md).

After this run completed, future research eligibility checks were strengthened to bind calibration to its source modules and re-score actual assigned faulty-window rewards from hash-bound raw responses. These checks reject missing source evidence, zero exposure and inconsistent rewards. They still permit exposure that erases all contrast and skips an update, provided the faulty window contains actual training updates elsewhere. This validation change did not alter or rerun the completed experiment. The original complete source snapshot remains in `provenance/source_snapshots/5dbf8b0475b0/`.
