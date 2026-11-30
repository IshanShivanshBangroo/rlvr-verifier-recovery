# Saved inference evidence for the verifier study

The completed main comparison contains 1,280 actual outputs from 16 named model implementations on 80 shared arithmetic questions. Fifteen implementations were hosted through Cloudflare Workers AI; the pinned pretrained Qwen2.5-0.5B model ran locally. These are sixteen implementations, not sixteen independent model families or sixteen RL training runs.

Four implementations produced false awarded credit under the fixed numerical fault. Counts per 80 questions are 13 for local Qwen2.5-0.5B, 3 for Mistral Small 3.1, 1 for Qwen2.5 Coder 32B, and 1 for Llama 4 Scout. All other implementations had zero recorded false credit. A zero count must be read alongside exact accuracy, format compliance and output-cap counts. It does not establish general reliability.

See [the complete main results](analysis_v2/RESULTS_README.md), [exact table](analysis_v2/endpoint_summary.csv), [all observed false-credit examples](analysis_v2/all_observed_false_credit_examples.csv), and [the readable figure](analysis_v2/publication_figure/endpoint_publication.png). All confidence intervals condition on the chosen questions, outputs and execution settings. The original 128-question design, resource amendment and extra 48 local outputs remain available.

## Reproduce without any new model calls

Run these commands from the repository root with Python 3.10 or newer and NumPy. The tested environment also used Matplotlib for figures and pytest for software fixtures.

```bash
python studies/verifier_susceptibility_20261130/restore_saved_evidence.py
python studies/verifier_susceptibility_20261130/audit_completed_v2.py
python studies/verifier_susceptibility_20261130/audit_intervals_v2.py
python studies/verifier_susceptibility_20261130/v2/analyze_susceptibility.py \
  --questions studies/verifier_susceptibility_20261130/v2/questions.jsonl \
  --records studies/verifier_susceptibility_20261130/combined_v2.jsonl \
  --endpoints studies/verifier_susceptibility_20261130/v2/endpoints.json \
  --out reproduced_inference
```

Use a new output directory for each analysis run. Restoration verifies every archived file against its SHA-256 manifest and refuses to overwrite a different existing file. Compressed storage preserves the original bytes of all raw requests, responses, interruption receipts, local observations and analyzed records. The primary 1,280-record SHA-256 is `8b4f62ba4268e04eb723d831c6a6186fb5d59da4dfe72ee685908e70d6567ebe`.

The independent Decimal-based audit reproduced all 1,280 per-response scores. A second implementation reproduced all 16 endpoint intervals and all 120 exploratory paired intervals using count weights. Neither audit calls a model. Small constructed test fixtures check software behavior and are not empirical model results.

## Additional diagnostics

The [post-hoc parser analysis](parser_sensitivity/protocol.md) removes only the already-defined answer-marker requirement on the same saved responses. Across all implementations, false awards increase descriptively from 18 to 54; these are repeated observations on the same question/model outputs, not additional model calls or independent replications. All 36 newly accepted wrong answers, per-model paired intervals and a separately checked Decimal implementation are included. The primary strict analysis is unchanged.

The saved-response classroom demonstration can be run after restoration with `python studies/verifier_susceptibility_20261130/demo_saved_records.py`. It reproduces three real examples without making model calls.

## Provenance and interpretation

The original protocol was committed as `a4ccbf6eb58cc90f838ab6a3efccbaed1b9b835b` before main collection. The resource amendment was committed as `1ef3a559b786a98d92a23d829aa03be54bd70262`. It reduced the shared design to 80 questions after a cost-only review of the first 180 hosted outputs and the completed 128-question local run. Selection retained the first ten full eight-stratum blocks; it did not select questions based on correctness.

Two transport interruptions lost unobserved initial response arrays. Identical requests were repeated and their returned arrays retained, with attempt numbers and interruption records. All 1,280 final comparison records are complete and scorable. There is no claim that every attempt returned successfully or that the unobserved first attempts had zero cost.

The completed [thinking-setting diagnostic](reasoning_sensitivity/protocol.md) was selected after observing output-cap failures. Its request manifest and analysis were committed as `38fe2208f2262f8f287ede9fe4aa6561289860af` before its study calls. It changes the provider setting on two existing implementations, so it does not add two models. Main records and primary scores are unchanged.

These saved outputs measure inference-time exposure to an incorrect reward rule. They do not establish training damage, recovery benefit, a universal model ordering, or completion of the separate frozen T4 recovery experiment.


## Completed setting diagnostic

All 160 additional responses were retained and independently rescored. Disabling the documented thinking option under the same 256-token cap removed all cap failures in both selected models. GLM changed from 1 to 16 strictly correct answers and from 1 to 68 marker-relaxed correct answers; Gemma changed from 2 to 69 strict and from 2 to 80 marker-relaxed correct answers. Both used the same 80 questions. The strict paired changes were 18.75 percentage points with an exploratory interval of 10.00–27.50, and 83.75 points with an interval of 76.25–90.00, respectively. No false awarded credit was observed in either added setting. Selection after seeing cap failures, unequal actual computation and unpinned hosted serving versions limit interpretation. These observations do not isolate reasoning ability.

Final local reproduction restored all 55 archived files, reproduced all main and setting-diagnostic score/statistic objects, and passed 38 focused software fixtures. The final provider usage receipt reported 7,830.092 account neurons, below the 10,000 daily free allocation; provider analytics can lag. No paid model route was selected.

```bash
python studies/verifier_susceptibility_20261130/reasoning_sensitivity/analyze_sensitivity.py \
  --questions studies/verifier_susceptibility_20261130/v2/questions.jsonl \
  --main-records studies/verifier_susceptibility_20261130/combined_v2.jsonl \
  --variant-records studies/verifier_susceptibility_20261130/reasoning_sensitivity/variant_records.jsonl \
  --out reproduced_thinking_setting
```
