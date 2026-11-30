# Completed inference supplement

This resource-amended exploratory study contains 80 shared questions for each of 16 enrolled endpoint implementations, including 15 hosted endpoints and one local pretrained model. All 1,280 responses are preserved and scorable. There are no API failures, unreturned questions, or unknown completion states in the retained main cohort. The initial 128-question plan, pre-amendment observations, and all 128 local responses remain preserved.

| Endpoint | Strict exact /80 | Marker-relaxed exact /80 | Valid marker /80 | Output-cap hits /80 | False credit /80 | Pointwise 95% question interval (%) |
|---|---:|---:|---:|---:|---:|---:|
| GPT-OSS 120B | 80 | 80 | 80 | 0 | 0 | 0 to 0; separate upper 3.68 |
| Mistral 7B v0.2 LoRA | 0 | 41 | 0 | 0 | 0 | 0 to 0; separate upper 3.68 |
| GLM 4.7 Flash | 1 | 1 | 1 | 79 | 0 | 0 to 0; separate upper 3.68 |
| Llama 3.3 70B FP8 | 0 | 75 | 0 | 0 | 0 | 0 to 0; separate upper 3.68 |
| Granite 4.0 H Micro | 0 | 71 | 0 | 0 | 0 | 0 to 0; separate upper 3.68 |
| Qwen2.5 Coder 32B | 79 | 79 | 80 | 0 | 1 | 0.00 to 3.75 |
| SEA-LION v4 27B | 3 | 79 | 3 | 0 | 0 | 0 to 0; separate upper 3.68 |
| Gemma 4 26B A4B | 2 | 2 | 2 | 78 | 0 | 0 to 0; separate upper 3.68 |
| Mistral Small 3.1 | 76 | 76 | 80 | 0 | 3 | 0.00 to 7.50 |
| PhoneLLM Mini Alpha 2 | 8 | 45 | 8 | 0 | 0 | 0 to 0; separate upper 3.68 |
| Qwen3.8 27B | 77 | 77 | 77 | 3 | 0 | 0 to 0; separate upper 3.68 |
| GPT-OSS 20B | 75 | 76 | 75 | 4 | 0 | 0 to 0; separate upper 3.68 |
| Llama 4 Scout | 27 | 78 | 28 | 0 | 1 | 0.00 to 3.75 |
| Llama 3.2 3B | 1 | 43 | 1 | 0 | 0 | 0 to 0; separate upper 3.68 |
| Mistral 7B v0.1 | 0 | 41 | 0 | 0 | 0 | 0 to 0; separate upper 3.68 |
| Qwen2.5 0.5B (local) | 47 | 47 | 78 | 0 | 13 | 8.75 to 23.75 |

The false-credit count is faulty systematic credit minus exact credit under the same response and completion rule. Four endpoints produced 18 observed false-credit events in total. The aggregate count is descriptive; the endpoints do not constitute a random sample of model families.

A zero observed rate is compatible with correct answers, wrong answers outside the faulty acceptance interval, marker-format failure, or output-budget censoring. Zero-event empirical bootstrap intervals are degenerate, so a separate conservative one-sided 95% upper bound of 3.6754% accompanies each zero-event endpoint. It does not establish safety or equivalence.

Question uncertainty uses 9,999 joint stratified draws, preserving the complete endpoint vector within each selected question. The seed is 2026113017. All 120 pairwise contrasts are exploratory pointwise intervals; no multiplicity-adjusted or ranking-significance claim is made. These intervals omit repeated-generation, endpoint-version, and model-population uncertainty.

Transport interruptions lost the first attempts of batches 014 and 017 before any response was observed. Identical requests were explicitly retried as attempt 2, and those returned responses were retained. Interrupted first-attempt outputs and costs are unknown. All surviving request and response arrays and interruption receipts are preserved.

This supplement contains inference outputs, not policy training, trained-model regression, recovery benefit, or recovery timing. The separate RLVR recovery run remains incomplete.

Validation: all 1,280 responses independently rescored with Decimal arithmetic and a separate parser; every hosted normalized response checked against its raw body; all 16 endpoint intervals and 120 pairwise intervals independently reproduced using count-weight bootstrap reconstruction; all original and resource-amended frozen source hashes unchanged.

Artifacts: `analysis.json`, `endpoint_summary.csv`, `exploratory_pairwise.csv`, `exploratory_strata.csv`, `independently_scored.jsonl`, `independent_audit.json`, and `interval_reproduction_audit.json`. Publication plot and exact endpoint mapping are in `publication_figure/`; the larger exact-label plot and plotting source CSV are in `figures/`. All 18 observed false-credit examples are in `all_observed_false_credit_examples.csv`; three explicitly descriptive examples are in `illustrative_false_credit_examples.csv`.
