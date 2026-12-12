# Retained-depth control

## Results

With 95 retained training rounds per policy, the 0.5B rollback branch answered 5,671 of 6,144 question–history pairs correctly, compared with 5,680 for continuation and 5,686 for clean training. Strict and numeric scores agreed on every prediction. No answer failed the required format or reached the generation limit. Each history used the same 2,048 addition questions.

| Training history | Rollback correct | Continue correct | Clean correct | Rollback only | Continue only | Net |
|---|---:|---:|---:|---:|---:|---:|
| 1173 | 1,897 | 1,898 | 1,900 | 35 | 36 | −1 |
| 1271 | 1,884 | 1,882 | 1,890 | 36 | 34 | +2 |
| 1379 | 1,890 | 1,900 | 1,896 | 34 | 44 | −10 |
| All three | 5,671 | 5,680 | 5,686 | 105 | 114 | −9 |

Across histories, 64 questions had more correct rollback predictions, 67 had more correct continuation predictions and 1,917 tied. Rollback minus continuation was −0.146 percentage points. The paired 95% bootstrap interval was [−0.749, +0.456] and the conservative Hoeffding interval was [−6.149, +5.856]. Neither establishes superiority or equivalence. These intervals condition on the three realized histories and fixed continuation schedules.

On the separate, previously used late panel, the two strategies had each received 30 rounds after discovery. Rollback retained only 35 rounds, while continuation retained 95. Strict correct counts for rollback35, clean35, clean95 and continue95 were 5,585, 5,585, 5,683 and 5,685. The gap of −100 predictions decomposes exactly into 0 − 98 − 2. Rollback35 and clean35 produced identical response token sequences on all 6,144 pairs and matched on each of three recorded policy digests. The count identity is descriptive. Different panels and additional training prevent a causal subtraction of the two results.

## Cost after discovery

| Branch or increment | Batches | Optimizer updates | Tokens | Generation (s) | Update (s) | Sum (s) | Whole rounds (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Continuation through depth 95 | 90 | 70 | 48,986 | 680.284 | 203.427 | 883.710 | 884.391 |
| Rollback through depth 35 | 90 | 69 | 49,261 | 699.893 | 224.126 | 924.019 | 924.743 |
| Additional depth 35 to 95 | 180 | 120 | 98,038 | 1,544.242 | 375.723 | 1,919.965 | unavailable |
| Rollback through depth 95 | 270 | 189 | 147,299 | 2,244.135 | 599.848 | 2,843.983 | unavailable |

Totals sum unrounded values across histories. The last row adds the two preceding rows. Restoration discards 60 rounds per history. The matched policy thus requires 90 new rounds per history after discovery, compared with 30 under continuation. The final stored step counts are 68, 67 and 68 for rollback and 59, 54 and 59 for continuation. These include steps inherited from the restored or continued state. Each batch has eight prompts with eight samples each. A batch is eligible for an update if any prompt group has both reward values. The extension had 60 skipped batches. The recorded optimizer calls agree with this rule throughout.

In the late runner, lines 308–326 of `run_late_repair.py` time the whole round from prompt selection through scoring, reward assignment, generation, optimization and rollout logging. This includes 0.681 s beyond generation plus update for continuation and 0.724 s for rollback over all three histories. Lines 347–354 of `run_retained.py` log generation and update separately, without the complete round interval. Compare generation plus update across both protocols. These sums omit restoration, evaluation, backup, checkpointing and idle time.

## Reproduction

Run `python -B check_tables.py` with Python 3 and NumPy 2.3.5 to reproduce the strict counts, contrasts, intervals and work totals from `question_vectors.csv` and `round_times.csv`. The question vectors retain all three histories in a single row. Each endpoint uses 19,999 PCG64 draws resampling 2,048 question rows with replacement, using seed 2026120209 for the saved analysis and 2026120212 for the matched analysis. Bounds use linear 2.5th and 97.5th percentiles. Only the matched rollback minus continuation comparison is designated primary. Secondary bounds are pointwise.

For raw verification, run `python -B recheck.py --retained PATH_TO_INDEPENDENT_AUDIT --late PATH_TO_EXTRACTED_LATE_RUN_PARENT`. The first folder contains the retained receipt and its export tree. The second contains the late study's run and analysis directories. The script checks pinned file digests, independently rescores decimal answer text with exact arithmetic, verifies batch eligibility and token counts, checks response and policy identities, and recomputes all seven contrasts and 21 history effects. It reads 34,560 training responses in 540 scheduled batches and 43,008 endpoint predictions. It makes no model calls and does not load tensor payloads. The independent audit receipt SHA-256 is `b685a8865bd15487e2dea5e5faf58077e039e13a047332aa5d1e1a4c0050f957`. The private retained archive SHA-256 is `1f83a47156dbf43ca1d5f9f3d714df314bfd77b2da97fd2d0c1214cf3634b057`.
