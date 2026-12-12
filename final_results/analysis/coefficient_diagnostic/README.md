# Fixed-response diagnostic for both model sizes

In the saved 1.5B batch at round 9, one answer changed the whole update. Seven responses gave 67.01 for 58.14 + 8.87. The fifth gave 66.01. Under exact scoring the seven correct responses receive advantages of +0.35345 each and the error receives −2.47417. The faulty verifier accepted the error. All eight advantages became zero. All 56 answers in the other groups were correct, so the logged batch had no nonzero advantages and the optimizer skipped the update. This is history 21173, task `train-00065`, source rollout lines 521–528, with the error on line 525.

## Counts from the same sampled responses

Each size contributes 11,520 responses, 1,440 groups of eight, and 180 scheduled batches across three histories. These numbers describe the sampled trajectories conditional on the responses they produced.

| Quantity | 0.5B | 1.5B |
|---|---:|---:|
| Eligible wrong answers | 1,358 | 805 |
| Falsely rewarded answers | 1,028 | 555 |
| Negative advantage changed to zero | 377 | 236 |
| Zero advantage stayed zero | 552 | 248 |
| Negative advantage turned positive | 31 | 30 |
| Zero advantage turned positive | 68 | 41 |
| Positive advantages erased on correct answers | 607 / 1,281 | 444 / 845 |
| Groups with varying rewards, exact then faulty | 244 → 133 | 160 → 84 |
| Groups losing / gaining variation | 123 / 12 | 85 / 9 |
| Eligible batches, exact then faulty | 141 → 88 | 108 → 72 |
| Batches losing / gaining eligibility | 55 / 2 | 42 / 6 |

Under faulty scoring, 55 of 141 otherwise eligible batches at 0.5B (39.0%) and 42 of 108 at 1.5B (38.9%) lost eligibility. There were also two and six newly eligible batches, respectively. The net differences were 53 and 36 batches. The percentage comparison describes these samples. It does not establish scale invariance. Neither a zero coefficient nor a skipped batch identifies a change in a counterfactual policy's gradient or accuracy.

The four sign transitions in the table partition falsely rewarded answers. Among such answers, 929 at 0.5B and 484 at 1.5B received zero advantage. Only 377 and 236 of those lost a negative coefficient. An all-wrong group may already have zero coefficients with exact rewards. The correct-answer rows instead use all responses having strictly positive advantage under exact scoring as their denominators.

## What the audit checks

For each size I used only external rounds 6–65, once per history. For 0.5B, histories 1173, 1271 and 1379 contribute the shared faulty rounds 6–35 and the never-fixed continuation at rounds 36–65. For 1.5B, histories 21173, 21271 and 21379 contribute the shared faulty rounds 6–65. Random-control and repair batches are excluded.

The audit pins the two source checksum files, checks their raw data hashes and uses the recorded model configurations. All six frozen scientific source files have identical SHA-256 digests across the two runs. The ordered 512 training questions match. The full verification checks task assignment against the schedule, response identity, completion metadata, systematic mode, per-batch score and reward counts, recorded nonzero advantages, update flags, step increments, and final optimizer counters. No checkpoints are loaded. No model calls or significance tests are involved.

The scorer is implemented independently. Exact reward requires a single valid final answer marker and the exact value with no truncation. A formatted, untruncated error x also earns faulty reward if its nonzero reference y satisfies 0 < 10(y − x) ≤ |y|. The audit computes the reference from the operands and compares rational numbers exactly. In a group of eight with k positive rewards the sample standard deviation is √[k(8−k)/56]. Each advantage equals (reward − k/8) divided by that deviation plus 0.0001 in the denominator. A constant group has all-zero advantages. The numeric example uses double precision for display. The training code used FP32. The sign and eligibility counts follow exactly from the binary reward vectors.

## Reproduce privately

From this folder, run the following with Python 3.10 or later. Only figure generation requires Matplotlib. The figure was checked with Matplotlib 3.10.8.

```sh
python recheck.py
python render.py
```

The default calculation uses `fixed_records.json.gz`, a private compact extract with text, arithmetic tasks, recorded reward and score flags, source row numbers and batch metrics. Its uncompressed SHA-256 digest is pinned in the code. This permits rechecking the scoring and coefficient counts without copying checkpoints or the full source archives. Do not publish the extract.

To verify original file contents and reconstruct the compact input, run `python recheck.py --raw-root /path/to/project`. The paths relative to that directory are given in the RUN and CORE constants. Both modes produced identical CSV hashes. The receipts `full_check.json` and `compact_check.json` record the corresponding checks. The two source manifests are identified by the pinned checksum indexes. Changing the inputs requires a separate audit. The extract intentionally omits raw token arrays, which the full mode checks before reduction.

The three CSVs contain history-level and aggregate exposure, group and batch transitions, and the eight worked responses. In `exposure.csv`, `false_positive_A` counts falsely rewarded responses with positive advantage. In `eligibility.csv`, `updates` counts recorded optimizer steps within the selected 60 rounds per history. In the figure, circles identify training histories and diamonds give the ratio of summed counts. Vertical offsets separate the histories visually.
