# Exploratory sensitivity to the provider thinking setting

## Scientific question and timing

Does disabling the documented thinking setting change observable arithmetic accuracy and false verifier credit under the same 256-token output cap? This diagnostic follows inspection of the completed 16-implementation main study. GLM-4.7-Flash hit the output cap on 79/80 questions and Gemma-4-26B-A4B-IT on 78/80. Selection therefore depends on observed censoring. This is an exploratory configuration sensitivity analysis, not a confirmatory extension or an independent model comparison.

This protocol must be saved and externally committed before the first diagnostic question call. A technical smoke prompt, 7+5, verified that the provider accepts the option and returns a short answer. It is outside the study question set. Main study data, scorers and frozen protocols remain unchanged.

## Fixed design

Use all 80 shared questions from `../v2/questions.jsonl` in their existing order, with SHA-256 `fcce7027dcc266c464fd765e74a466c5321c1c5090dbcc70e41485aef58e1192`. The set has eight task by integer-digit strata, ten questions each. It contains 40 additions and 40 subtractions, with five positive and five negative subtraction results in each digit stratum.

The two source endpoints are `@cf/zai-org/glm-4.7-flash` and `@cf/google/gemma-4-26b-a4b-it`. Create one variant ID for each endpoint and retain the original endpoint ID as the pairing key. Use the identical user prompt, temperature zero and maximum completion tokens 256. Change only the documented provider parameter `chat_template_kwargs.enable_thinking` from its default true to false. Retain raw request and response metadata, usage, finish reason, timestamps and transport attempts.

There are 16 model implementations and 18 evaluated settings after this diagnostic. The two additional settings must never be counted as two additional models. The local Qwen and other thirteen hosted main settings receive no additional calls for this analysis.

## Scoring and comparisons

Reuse the main study exact rational arithmetic, strict `#### NUMBER` final-line parser, relaxed final-line numeric diagnostic, systematic underestimate fault and completion classification. A reported length stop or completion count at least 256 takes precedence and produces censored zero strict and faulty credit. An unknown stop with a count below 256 is operationally complete. If both completion indicators are unknown, the response is missing for the full-sample estimate. API errors are missing rather than incorrect. Retain every failure and do not retry a successful wrong answer.

For each selected model, report default and disabled strict accuracy, relaxed numeric accuracy, output-cap count, format validity and false reward rate on the same 80 questions. Report disabled-minus-default strict accuracy and false reward rate as paired differences. Use 9,999 joint question bootstrap draws stratified by the existing eight strata, retaining ten resampled questions per stratum and preserving the pairing between settings. Use NumPy PCG64 seed 2026113017, as declared in the independent analysis specification. Intervals are pointwise exploratory intervals conditional on these endpoint versions, prompts and decoding settings. They do not account for selection of endpoints after observing censoring.

Inspect all comparisons, including no change or worse performance. Do not choose a preferred setting based on correctness for substitution into the main results. Missing outcomes require full-sample bounds and an explicit completeness statement. The systematic-minus-exact credit identity must hold per response and in every aggregate. The main study retains its original provider-default results and all 1,280 responses.

## Resource and interpretation limits

The sensitivity study has a maximum allocation of 500 Cloudflare neurons, including its technical smoke calls and any transient retries. Stop before any next batch whose projected cost would cross this allocation. The absolute cumulative daily usage stop is 9,500 neurons, leaving a 500-neuron reserve within the 10,000-neuron free allocation. Record timestamped provider usage queries, reported response usage and any unknown interrupted-request costs; provider aggregate reporting can lag. The maximum is three attempts for a transient technical failure, with the first returned successful response retained. A successful wrong or badly formatted response is never retried. Retain a quota interruption if it occurs rather than claiming completion.

This changes a provider-specific setting under a fixed cap, so differences describe the complete execution configuration. They do not isolate a general causal effect of reasoning ability, compare equal computation, establish model superiority, measure RL training damage or estimate recovery. Host versions and scheduling may vary across the two collection periods.
