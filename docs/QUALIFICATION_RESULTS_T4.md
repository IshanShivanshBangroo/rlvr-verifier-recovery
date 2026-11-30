# Completed T4 training qualification

The two-seed qualification found a numerical accuracy loss after systematic verifier errors on held-out addition questions. Both seeds passed the previously declared exposure, random-control and target-deficit gates. This supports a separately frozen recovery experiment. It does not yet establish whether correcting the verifier or rolling back the training state produces better recovery.

The run is `20261130T033115Z-development-33bc4814`. It used the pinned Qwen2.5-0.5B-Instruct model on one Tesla T4, FP32, rank-eight LoRA, eight questions per round and eight sampled responses per question. Each seed had five clean-prefix rounds and a fixed 30-round fault window. Clean and random controls started from the same pre-fault state. The `continue` branch saved the systematic endpoint with **zero recovery rounds**. No never-fixed or rollback recovery experiment was performed in this qualification.

The exact rule accepted correct responses and eligible numerical underestimates within 10% of the reference answer. Training used the declared single-update group-relative objective, temperature 1, top-p 1 and top-k 0. Held-out evaluation generated one new greedy response per question with a 32-token cap. These endpoint results are greedy accuracy, not pass@8.

## Completed evidence and audit

| Quantity | Completed value |
|---|---:|
| Independent training seeds | 173 and 271 |
| Executed rollout rounds | 190 |
| Actual optimizer updates | 117: 61 and 56 by seed |
| Training responses | 12,160 |
| Independent screening responses | 2,048 |
| Evaluation responses across recorded checkpoints | 9,800 |
| Total saved response records | 24,008 |
| Main inventory/lineage checks | 24 passed |
| Independently rescored records | 24,008; zero discrepancies |

The 9,800 evaluation records include repeated evaluation of the same frozen question sets at different model states. They are not 9,800 independent held-out questions. Each seed used 256 addition questions, 256 subtraction questions, and a separately selected reliable cohort. Training, development, screening and held-out operand pairs were disjoint.

The main audit checked file inventory and hashes, frozen tasks and exact references, score reproduction, complete rollout groups, reward rules, actual update metrics, checkpoint lineage and cursor clocks, evaluation coverage, and endpoint summaries. A second implementation used separate parsing and exact rational arithmetic to score all 24,008 raw responses. Both the Colab analysis and the independent local rerun completed successfully. Hashes establish record consistency, not external attestation of model generation.

## Fault exposure and random control

| Fault-window quantity | Seed 173 | Seed 271 |
|---|---:|---:|
| Systematic training responses | 1,920 | 1,920 |
| Eligible wrong responses on the systematic branch | 323 | 317 |
| Actual systematic false rewards | 260 | 272 |
| Distinct questions receiving a systematic false reward | 54 | 59 |
| Groups containing correct and falsely rewarded responses | 39 | 45 |
| Actual optimizer updates in the systematic window | 17 | 13 |
| Actual false rewards on the random branch | 185 | 147 |
| Random rounds with a placement choice | 12 / 30 | 10 / 30 |
| Random assignments differing from the same-output systematic rule | 10 / 30 | 10 / 30 |

Each seed exceeded the declared minimum of 16 false rewards across eight questions, eight mixed groups, and an actual faulty-phase optimizer update. Each also exceeded the required eight random rounds with a placement choice and five different realized assignments.

The random control has a placement choice only when `0 < K < E`, where `E` is the number of eligible wrong responses in its batch and `K` is the systematic rule's counterfactual false-positive count on those same responses. Across both seeds, 22 of 60 random rounds had a choice; 20 realized a different assignment. The remaining 38 rounds had no alternative placement because `K=0` or `K=E`.

Within a random branch's batch, the false-positive count is exactly matched. Once policies diverge, their responses and cumulative false-positive counts differ. The observed systematic-versus-random outcome therefore compares two evolving reward rules. It does not isolate reward placement at an identical trajectory-wide corruption budget.

The systematic rule made all rewards positive in 34 of 56 and 40 of 57 groups that had mixed correct/incorrect outcomes under exact scoring. Their within-group advantages consequently became zero. This documents how frequently the known group-relative mechanism occurred in this run; it does not by itself establish that erased groups caused the held-out loss.

## Held-out addition loss

All counts below use the same 256 frozen addition questions within each seed.

| Model state | Seed 173 | Seed 271 |
|---|---:|---:|
| Initial model | 223 / 256 | 223 / 256 |
| Pre-fault model, after five clean rounds | 221 / 256 | 221 / 256 |
| Clean control at discovery | 230 / 256 | 232 / 256 |
| Systematic condition at discovery | 205 / 256 | 208 / 256 |
| Random control at discovery | 224 / 256 | 226 / 256 |

| Paired difference, percentage points | Seed 173: estimate [95% interval] | Seed 271: estimate [95% interval] |
|---|---:|---:|
| Clean minus systematic | 9.77 [5.08, 14.45] | 9.38 [4.69, 14.06] |
| Pre-fault minus systematic | 6.25 [1.56, 11.33] | 5.08 [0.39, 9.77] |
| Random minus systematic | 7.42 [3.91, 10.94] | 7.03 [3.12, 10.94] |

These are 95% percentile intervals from 10,000 paired-question bootstrap resamples, conditional on each trained seed. Every evaluated answer in the run satisfied the format rule and completed without truncation. Strict and numerical endpoint scores therefore coincide, and the observed addition loss is not explained by format or completion failures.

The pre-fault comparison matters: a lower score than the clean control could otherwise reflect slower improvement. Here, both systematic branches also lost performance relative to their own pre-fault state, and the paired intervals exclude zero within each seed. This supports numerical competence loss in this development setting. It is not a broad population estimate over models or training randomness; only two training seeds were run. Reported exact paired tests are descriptive, and no new multiplicity-adjusted claim is introduced after observing the results.

## Independent reliable cohort

Before any update, 128 separate addition questions per seed received eight sampled responses each. The fixed rule selected questions with at least seven strict passes. All selected questions were then retained and evaluated using fresh greedy responses at every checkpoint.

| Cohort measurement | Seed 173 | Seed 271 |
|---|---:|---:|
| Selected questions | 100 / 128 | 101 / 128 |
| Fresh initial baseline | 100 / 100 | 101 / 101 |
| Fresh pre-fault score | 99 / 100 | 101 / 101 |
| Clean endpoint | 97 / 100 | 100 / 101 |
| Systematic endpoint | 91 / 100 | 91 / 101 |
| Random endpoint | 94 / 100 | 97 / 101 |
| Pre-fault minus systematic, percentage points [95% interval] | 8.00 [3.00, 14.00] | 9.90 [4.95, 15.84] |

Screening responses were not reused as a baseline. The cohort results support the held-out addition result while preserving that separation. Selection remains noisy: these intervals condition on the chosen cohort and do not include uncertainty about which questions would qualify under a new screening sample. The full, unselected held-out addition set remains primary.

## Adjacent-task result

Subtraction was evaluated on 256 separate questions per seed and received no training reward. Its pre-fault, systematic and clean counts were 233, 231 and 236 for seed 173, and 235, 235 and 237 for seed 271. The pre-fault-minus-systematic differences were 0.78 percentage points [−1.95, 3.52] and 0.00 [−1.56, 1.56].

This run does not demonstrate consistent spread to subtraction. The intervals still permit small effects, and subtraction appears in a fixed prompt example. The result cannot establish preservation of general language-model capabilities.

## Runtime, restoration and provenance

The manifest records 3,136.99 seconds of elapsed run time, about 52.28 minutes, on a Tesla T4 with 14.56 GiB total device memory. This excludes provider queue time and interruption downtime. Training generated 103,157 tokens; evaluation generated 80,400; independent screening generated 17,588. Actual update counts and measured generation, update, evaluation and restore durations are preserved in the [cost table](../results/qualification_figures_t4/measured_costs_by_seed.csv). Equal rollout rounds do not imply equal token or wall-time cost. The recorded peak process RSS is host memory, not peak GPU allocation for the complete training study.

The original training process exited successfully with code 0. The subsequent ZIP export failed because its log path was relative to the wrong directory, and the original runtime ended. The complete raw records and checkpoints were restored from the final committed backup, with 47 backup files verified. The unchanged runner finalized the already completed inventory; it performed **zero new training rounds** and discarded no uncommitted log rows. The apparent resume entry in the manifest records this finalization, not another scientific training attempt. See the [restore receipt](../results/qualification_restore_receipt.json) and [finalization log](../results/qualification_finalization.log).

The final [checksum index](../results/qualification_training_t4/20261130T033115Z-development-33bc4814/checksums.json) preserves the complete raw-file and checkpoint hashes. The independent audit also records the six response-file hashes. The full identifiers binding this analysis are:

```text
Final manifest SHA-256
f6cb55e203b09ee0fa613b6d443f3d6a36a0db98591e116f7f6f0f70bc16df94

Final checksum-index SHA-256
aeedd4d60d7872686fcd7e771ed11ba5fd3444693adb4ee89cb8e9345de59e4a

seed_173/evaluations.jsonl
ea67580d61b138b86c758ef0a3c75f087a20dfabe13b291cfe516c3e88e343cd
seed_173/rollouts.jsonl
dbdc5c2c1dfc2c68cc05003f5fd3af555d7c66d55546458e9efc8dddae9c740f
seed_173/screening.jsonl
021dbf5c89eda84b958bc9a298197752cfa05b70c02dfc51dbbee70185eb4d31
seed_271/evaluations.jsonl
5922afa9d3e88853c3c9f10792d01619fb69e3def5e39ca60c780b049d50a3de
seed_271/rollouts.jsonl
47f3a4adb903606d7b27643a48279d8c3be56538220b15bccb874f6790534b21
seed_271/screening.jsonl
0d99803a4463fdfbc9638e807128640650411c6f5a90dbcb59aebc3b70eb5ff5
```

## Reproducible figures and next experiment

The [figure index](../results/qualification_figures_t4/FIGURES.md) contains five inspected PDF/PNG figures: training exposure and control informativeness, strict/numerical/format paired endpoints, and independent screening with reliable-cohort outcomes. Exact CSV source tables and a plot manifest accompany them. The full local [qualification analysis](../results/qualification_analysis_t4_local/qualification_analysis.json) retains every declared gate, paired comparison, error concentration, screening decision and audit result.

These are completed development findings. The earlier CPU study and unsuccessful calibration attempts remain available; they are not replaced by this result. The next question is whether correcting the verifier closes the documented deficit, and how that compares with complete pre-fault-state rollback. Persistence and recovery have not been measured here.

A future study needs new training seeds, fresh disjoint data, the five frozen conditions, and the precision plan for the actual rollback-versus-correction contrast. The [precision addendum](CONFIRMATORY_PRECISION.md) specifies 2,048 held-out questions per task for the conservative plan; the qualification analyzer's 512-question proxy is not sufficient justification for that different contrast. The [guarded preparation procedure](POST_T4_AUDIT.md) must validate the completed evidence before freezing the new run. Neither its preparation nor these qualification results count as an executed recovery study.
