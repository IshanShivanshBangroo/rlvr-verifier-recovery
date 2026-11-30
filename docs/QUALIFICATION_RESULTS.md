# Fresh development qualification

This experiment generates actual responses from the pinned Qwen2.5-0.5B-Instruct checkpoint on CPU. It evaluates the existing prompt and fixed 10% underestimate rule before another training study. No policy updates were performed in this calibration. Random assignments below are counterfactual scores on the saved responses, not outputs of a trained random-control policy.

## Data and execution

- 64 previously unused decimal-addition questions, eight sampled responses per question, 512 responses total.
- Data seed 473011; generation seed 715031; the original `fewshot` prompt.
- Temperature 1, top-p 1, top-k 0, repetition penalty 1; cap 32 generated tokens; generation batch four.
- Pinned model revision `7ae557604adf67be50417f59c2c2f167def9a775`.
- CPU float32, four threads, no GPU; measured elapsed time 347.96 seconds and peak process RSS 3.15 GiB.
- Question operand pairs were excluded by identity against prior saved experiments before inference. No question was selected using its model outputs.

## Observed results

| Quantity | Count |
|---|---:|
| Strict correct responses | 425 / 512 (83.01%) |
| Responses satisfying the answer format | 488 / 512 (95.31%) |
| Truncated responses | 1 / 512 |
| Eligible wrong responses | 63 |
| Wrong responses accepted by the systematic rule | 28 |
| Questions with at least one false reward | 9 / 64 |
| Questions with both a correct response and a false reward | 9 / 64 |

The observed format rate passes the declared 95% feasibility threshold. A 95% prompt-group bootstrap interval, using 10,000 resamples and seed 721039, is 93.55% to 97.07%. Passing this observed threshold does not guarantee a population format rate above 95%.

## Random-control opportunity

Consecutive question groups were combined in fixed batches. For each batch, `E` is the number of eligible wrong answers and `K` is the number accepted by the systematic rule. A count-matched random control has a choice only when `0 < K < E`.

| Questions per batch | Total batches | Batches with a choice | Batches where a sampled random assignment differs |
|---:|---:|---:|---:|
| 2 | 32 | 3 | 2 |
| 4 | 16 | 4 | 2 |
| 8 | 8 | 5 | 5 |

At eight questions per batch, all five batches exposed to false rewards have a placement choice. The other three batches contain no systematic false rewards. This supports eight-question training batches as a development choice; it does not establish how often the control remains informative after policy updates. The training study must measure the same quantities on its own outputs.

## Evaluation throughput

A separate greedy benchmark reused 32 of these development questions and compared batch sizes 4, 8 and 16. All 32 output texts and completion flags matched exactly across the three settings. Each setting obtained 31 correct responses and 32 valid formats.

| Greedy batch size | Seconds per response |
|---:|---:|
| 4 | 0.633 |
| 8 | 0.528 |
| 16 | 0.511 |

Batch 16 is the selected evaluation setting. This one benchmark checks numerical agreement on these development questions; it does not prove batch invariance for every subsequent trained checkpoint.

## Verification and files

An independent scorer using rational arithmetic checked every saved calibration score. All 512 records passed score, task-identity, response-count, token-cap, completion, uniqueness and hash checks. All 182 repository tests passed. Unit-test fixtures are separate from experimental model responses.

- `results/qualification/qwen05b_fresh_64x8_cap32/`: raw responses, exact task list, per-batch diagnostics, source snapshots and manifest.
- `results/qualification/qwen05b_fresh_64x8_cap32_audit.json`: independent audit.
- `results/qualification/qwen05b_greedy_batch_benchmark/`: all 96 benchmark outputs and timings.
- `results/qualification/calibration_decision_evidence.json`: confidence interval, hardware and decision context.

These results establish a more useful development configuration. They do not yet demonstrate capability regression, its spread, or recovery.
