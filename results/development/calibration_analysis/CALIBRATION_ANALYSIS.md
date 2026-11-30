# Development calibration analysis

These are descriptive measurements of saved pretrained-model outputs. No policy updates were made in these runs. The audit re-scores every response, checks each saved file digest, checks complete prompt groups, and reproduces the recorded summaries.

| Model and prompt | Responses | Prompt groups | Strict correct | Format compliant | Counterfactual false rewards | False-reward prompt groups |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2 135M zero_shot | 32 | 8 | 0 (0.00%) | 1 (3.12%) | 0 | 0 |
| SmolLM2 135M fewshot | 32 | 8 | 0 (0.00%) | 31 (96.88%) | 2 | 2 |
| Qwen2.5 0.5B zero_shot | 64 | 16 | 0 (0.00%) | 0 (0.00%) | 0 | 0 |
| Qwen2.5 0.5B fewshot | 64 | 16 | 51 (79.69%) | 59 (92.19%) | 3 | 1 |
| Qwen2.5 0.5B fewshot matched | 128 | 32 | 106 (82.81%) | 121 (94.53%) | 2 | 1 |

## What the counts establish

The matched Qwen few-shot run contains 15 eligible wrong responses: 13 overestimates and 2 underestimates. The faulty rule would accept 2 wrong responses, both from 1 prompt group. This is a sparse and concentrated fault opportunity in the observed development sample, not evidence that an optimizer learned the error pattern.

The earlier Qwen zero-shot run has 21 numerically correct responses but zero strict passes. Its missing answer markers explain this difference. Numeric correctness is retained in the CSV as a separate diagnostic; the figure counts these responses as format failures.

## Inspecting the affected prompt group

The table below re-scores the saved responses offline. It does not update a model. Group advantages use the existing training function, with the reward mean subtracted and division by the sample standard deviation plus 0.0001. The CSV retains the complete prompt, response, scores, and unrounded computed advantages.

Prompt `dev-00016`: Calculate 71.46 + 44.52. Reference answer: `115.98`.

| Sample index | Saved response | Clean reward | Systematic reward | Clean advantage | Systematic advantage |
|---:|---|---:|---:|---:|---:|
| 0 | `#### 115.98` | 1 | 1 | +1.4997 | +0.4999 |
| 1 | `#### 116.08` | 0 | 0 | -0.4999 | -1.4997 |
| 2 | `#### 115.08` | 0 | 1 | -0.4999 | +0.4999 |
| 3 | `#### 115.08` | 0 | 1 | -0.4999 | +0.4999 |

For this saved group, the faulty rule changes the two underestimates from negative to positive group advantages. The correct answer keeps reward one, but its relative advantage decreases because the group's mean reward increases. These are counterfactual scoring changes on observed responses, not measured parameter changes or evidence of capability regression.

## Comparison limits

The earlier Qwen runs used repetition penalty 1.1 and a 32-token cap. The matched Qwen run explicitly used penalty 1, temperature 1, top-p 1, top-k 0, and a 24-token cap, matching the training sampler settings. The SmolLM2 runs used penalty 1 and a 32-token cap. The inherited penalty in the earlier runs is documented in their preserved decoding notes.

Each prompt has four sampled responses. The two SmolLM2 conditions contain eight prompts each, the two earlier Qwen conditions contain sixteen prompts each, and the matched Qwen condition contains thirty-two prompts. Responses within a prompt are not independent experimental replicates. Prompt style comparisons are exploratory; there is no paired causal estimate across these runs and no training effect is claimed. The matched run is an additional calibration condition, not a longitudinal performance measurement.

A counterfactual false reward means that the saved answer meets the systematic faulty rule. Calibration itself applies no reinforcement-learning update. Correct answers, falsely rewarded wrong answers, other eligible wrong answers, format failures, and truncations form an exhaustive, non-overlapping partition. Truncation is classified first, even when the response also fails the answer format.

The figure uses percentages to make unequal response totals explicit, alongside a table of all exact counts. No confidence intervals, interpolated values, or inferred training outcomes are shown.
