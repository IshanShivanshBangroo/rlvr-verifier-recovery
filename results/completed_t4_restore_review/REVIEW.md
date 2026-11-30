# Completed T4 evidence and runtime planning

The restoration and finalization did not alter the saved scientific outputs. Of 47 files bound by the final committed snapshot, 46 remain byte-identical. Only `manifest.json` changed, and its original bytes are preserved in the interrupted-attempt archive. The changes are completion status, timestamps, resume history and 0.010754681 seconds of finalization time. All 17 preservation checks pass, as does the complete 49-file final checksum inventory.

The captured resume cursor has `seed_index: 2`, matching both configured and completed seeds. The unchanged runner skips each completed seed before model loading. The restored logs have neither extra rows nor discarded committed data. This supports the receipt's statement that finalization performed no new generation or policy updates.

| Saved records | Seed 173 | Seed 271 | Total |
|---|---:|---:|---:|
| Training rounds | 95 | 95 | 190 |
| Training responses | 6,080 | 6,080 | 12,160 |
| Independent screening responses | 1,024 | 1,024 | 2,048 |
| Greedy evaluation responses | 4,896 | 4,904 | 9,800 |
| Unique evaluation calls | 8 | 8 | 16 |
| Independently selected reliable questions | 100 | 101 | 201 across seed-specific selections |

There were 117 actual optimizer updates across the 190 executed rounds. Evaluation calls repeat the frozen questions at successive checkpoints; these response totals are not counts of independent training replicas or unique test problems.

## Measured timing

The final committed run recorded 3,136.98 active seconds, approximately 52.28 minutes. The later wall-clock finalization timestamp includes time outside model execution and should not be used as training duration.

- Training rounds: 1,787.39 seconds, averaging 9.407 seconds per round.
- Greedy evaluation: 534.85 seconds for 9,800 responses, averaging 0.054577 seconds per response.
- Each evaluation call used 612 or 613 responses and averaged 33.43 seconds.
- Timing fields repeat across task summaries from the same evaluation call. They were counted once per seed, branch and checkpoint, not summed three times.

## Projection for the proposed full study

The unrun design has three seeds, 245 training rounds and 31 evaluation calls per seed, with 2,048 held-out questions in each of two tasks. At comparable throughput, its projected duration is **8.50 hours** on one T4.

| Component | Projected hours |
|---|---:|
| 735 training rounds / 47,040 training responses | 1.92 |
| 93 evaluations, including 380,928 held-out responses and the reliable cohort | 5.92 |
| Independent screening | 0.10 |
| 261 checkpoint saves | 0.53 |
| Branch restoration and remaining overhead | 0.04 |
| Total | 8.50 |

Training and evaluation rates are measured. Screening duration is inferred from stochastic-generation throughput. Checkpoint cost is estimated from the two zero-round continuation branches, and the remaining model-loading overhead is obtained by subtraction. The JSON gives every assumption and calculation.

This is a planning estimate, not a measured future result or a guaranteed completion time. It assumes comparable hardware, software, answer lengths and update activity. Longer outputs, larger log inventories, Drive transfers, extra audits, interruption and runtime loss can increase elapsed time. The preservation audit establishes unchanged saved bytes; substantive scientific interpretation comes from the separate qualification analysis.
