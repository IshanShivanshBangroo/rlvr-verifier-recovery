# Model susceptibility to a fixed numerical verifier fault

Resource amendment V2

Separate inference-only supplement, amended on 30 November 2026 after the first 180 hosted main responses on twelve common questions. This is an exploratory resource amendment, not completion of the original 128-question plan and not an external preregistration.

## Reason, timing and preserved evidence

The original study specified 128 shared questions. After the first twelve common questions were returned by all fifteen hosted endpoints, the aggregate main-call usage was 1,114.96 neurons. Separate technical checks had consumed 70.08 neurons. Linear extrapolation gives approximately 11,962.99 neurons for 128 questions, exceeding the verified 10,000-neuron daily free allowance. The same resource estimate for eighty questions is approximately 7,503.15 neurons including technical checks, leaving a reserve. This forecast is not a guarantee; actual usage continues to be checked and collection must stop before paid usage.

To retain every enrolled model and complete balanced strata under the free-only constraint, the revised main set is the first ten complete eight-question blocks, eighty questions total. It contains forty addition and forty subtraction questions, ten questions in each operation/difficulty stratum, and five positive and five negative subtraction answers per difficulty. The selection is determined solely by original record order and aggregate resource use. It does not use accuracy, false-credit counts, answer content or favorable subsets. The first 180 hosted responses are retained and contribute to V2; they are not new post-amendment evidence.

All original V1 files, hashes, raw requests, responses and collection notes remain unchanged. The sixteen-entry roster, prompting, output caps, scoring rules and conditional estimands remain the same. Only sample size and its required validation/bounds are changed in a separate V2 analysis copy. If the local run produced all 128 original answers, retain all of them; use only its first eighty in the shared main comparison. Its extra forty-eight responses are separate original-plan diagnostics and cannot be pooled into the eighty-question result.

Record the amendment time and external commit before hosted collection proceeds beyond the twelve completed questions. Report the original plan and this change in the paper. The resulting uncertainty intervals are exploratory, conditional on this amended design. Smaller sample size reduces precision, and the decision to amend followed partial collection. Do not describe V2 as an unchanged pre-collection confirmatory study.

## Question and boundary

Across fifteen available hosted model endpoints and one locally executed pretrained model, how often does a fixed one-sided numerical verifier fault award credit to an incorrect arithmetic answer under a common prompt and output budget?

This supplement measures the susceptibility of actual generated answers to an offline verifier fault. It performs no policy update, adapter training, verifier correction during training, checkpoint restoration or recovery experiment. Its results cannot complete or replace the frozen RLVR study. The hosted endpoints and local model are named implementations observed at the collection time, not sixteen independent model families. Provider-managed weights, inference implementation and revisions can differ or change. The local run is a pretrained baseline with no adapter or policy update, separate from the trained policies in the RLVR experiment.

A low false-reward rate, including zero, is a valid result. No question, difficulty level, model or parser is selected using main-answer correctness, format compliance or the measured verifier effect. The resource amendment uses a fixed prefix of the originally specified question order. Existing RLVR training and evaluation remain unchanged.

## Eligibility and model roster

Use fifteen general text-generation endpoints available within the connected service's existing free allocation and one local pretrained Qwen2.5-0.5B-Instruct model at revision `7ae557604adf67be50417f59c2c2f167def9a775`. The local model uses CPU FP32, no LoRA adapter, its own pinned tokenizer and chat template, `do_sample=False`, and `max_new_tokens=256`. Preserve the exact model/tokenizer identities, package versions and local generation arguments. A technical smoke request on the separate expression 7 + 5 may establish API availability and request compatibility before collection. It must not determine eligibility based on correctness or formatting. Permanently unavailable endpoints are retained in the availability log. Eligibility may also use technical-smoke resource cost to keep the entire design inside the verified free allocation. The hosted `@cf/google/gemma-2b-it-lora` endpoint is excluded because its separate simple technical request consumed 37 neurons, making the planned collection budget uncertain. This exclusion precedes all main-question answers and is based on resource use, not correctness. Available replacements can be selected using catalog capability, access status and resource feasibility before any main-question call. Preserve every excluded endpoint and reason in the availability log.

The exact final roster, execution route, API or local model identifiers, revision where available and parameter names are preserved from the original roster. The revised question hash and resource amendment must be bound in the V2 `FREEZE.json` and externally committed before any further main question is submitted. Include every later endpoint failure and every enrolled endpoint in the results. No model may be dropped because its answers are weak. Do not claim sixteen completed implementations unless all sixteen enrolled entries actually return the required question records. Label the local pretrained baseline separately in tables and plots.

## Questions and prompts

The V2 file `questions.jsonl` contains the byte-preserved first eighty records of the original 128-question file, blocks zero through nine. The original questions were generated with Python random seed 2026113016. No question is regenerated. There are eight equal strata, decimal addition or decimal subtraction crossed with two, three, four or five integer digits per operand. Each stratum contains ten questions. Every operand has two decimal places. Each subtraction stratum has five positive and five negative answers, avoiding zero references.

A two-digit integer part means an operand from 10.00 through 99.99; five digits means 10000.00 through 99999.99. Reference answers are computed from integer cents without floating-point rounding. Unordered operand pairs are unique across all 80 questions. The generator excludes 6,640 pairs recovered from prior study question files, including all pairwise combinations of operands in the earlier multioperand decimal pilot and the fixed prompt demonstrations. Earlier natural-language word problems are not the same two-operand task format and cannot be mapped to this exclusion rule. The exclusion source files and their hashes remain in the original V1 `question_manifest.json`; the V2 manifest records the original question identity and exact prefix-selection rule.

All implementations receive the same user-message text for a given question, with no model-specific example, hint or added system message. The local implementation applies its model-provided chat template; hosted implementations use their service-provided templates. These execution differences are recorded and limit direct model-only attribution. The fixed message requests an exact calculation and one line containing `#### NUMBER`, without explanation. The question order interleaves all eight strata in ten blocks, with a fixed shuffle within each block. This is a designed equal-weight mixture across difficulty and operation, not the natural frequency of arithmetic requests.

Questions SHA-256

`fcce7027dcc266c464fd765e74a466c5321c1c5090dbcc70e41485aef58e1192`

## Generation and collection

Hosted calls request temperature 0 and a 256-output-token maximum, using each endpoint's documented `max_tokens` or `max_completion_tokens` field. Local generation uses greedy decoding through `do_sample=False` and the same 256-new-token cap. Temperature and sampling filters are not applied to the greedy local run. Other sampling and reasoning controls remain at provider defaults and are recorded. Do not silently disable reasoning on some endpoints. No tools, web access, retrieval, function calls or custom adapters are supplied. Local generated token IDs and decoded text are retained; local end-of-sequence and cap status determine finish metadata under the same completion rules. Preserve request JSON, complete raw response, endpoint identity, timestamps, latency, usage and finish reason when returned. A provider may count hidden reasoning tokens within the same budget; this limitation must be reported.

A technical response on the smoke question is not research evidence. Smoke responses and their usage are stored separately. Main calls contain exactly one frozen question per request. They may execute in batches for efficiency, but answers remain individually identified. The normalized record must retain an exact match to the frozen question ID, prompt and reference.

Use at most three attempts for a transient request failure, always with the identical request body. Record every attempt and select the first successful response. Never retry a successful but wrong, poorly formatted, empty, refused or truncated answer. Permanent access or schema failure is recorded without repeated identical attempts. If collection exhausts the verified free allocation, stop and preserve partial evidence. Do not enable paid access or switch to a paid provider. A complete figure must not silently exclude a failed endpoint.

## Completion status and missing observations

A successful API response is an observed model output even when its text is empty or does not follow the answer instruction. It is not an API failure.

Classify completion using the following fixed precedence.

1. An explicit length or maximum-token stop, or a reported generated completion count at or above 256, is censored by the output budget. Such an answer receives no strict or fault-accepted credit.
2. An explicit normal stop or end-of-sequence reason, or a reported completion count below 256 when no length stop is present, is operationally complete.
3. If neither finish reason nor a usable completion-token count establishes completion, the status is unknown. Do not silently assume absence of truncation. Parse and arithmetic diagnostics may still be reported, while completion-dependent scores remain missing.

API failures remain missing, not incorrect arithmetic responses. Report the full 80-question coverage, successful-output count, known-completion count, censored count and unknown count for every enrolled endpoint. For incomplete scoring coverage, provide the observed count and full-sample lower and upper bounds obtained by assigning each missing binary score zero or one. Do not publish full-protocol point estimates or paired comparison intervals for an endpoint lacking all 80 completion-dependent records. Incomplete endpoints remain in the availability and coverage table.

## Scoring

Compute reference answers independently from the integer-cent operands. The exact evaluator accepts the correct final numeric answer with the prescribed marker and no budget censoring. Its grammar permits ordinary decimal notation, signs and correctly grouped thousands separators; it rejects duplicate answer markers, trailing units, nonfinite values and unsupported number notation. Marker-relaxed numeric correctness is a separate diagnostic that permits an entirely numeric final line without `####`. It does not search reasoning text for a matching number.

The systematic verifier preserves every exact correct reward. For an otherwise eligible wrong answer yhat and nonzero reference y, it also awards credit when

`-0.10 <= (yhat - y) / abs(y) < 0`.

Use rational or integer arithmetic for the boundary test. This is the same one-sided ten-percent fault as the existing RLVR implementation. The denominator uses the absolute reference, including for negative subtraction answers. A correct response must never lose reward. A formatting failure, censored output or unparseable answer receives no faulty reward under this rule.

The primary endpoint-specific measure is false awarded credit per question, the number of incorrect answers accepted by the fault divided by 80. It is exactly the difference between systematic-verifier credit and exact-verifier credit when all questions are scorable. This measures optimistic credit inflation on generated answers. It does not establish that training would amplify those errors.

Report exact and marker-relaxed accuracy, format compliance, truncation, and eligible wrong-answer counts separately. Also report fault acceptance among eligible wrong answers when that denominator is nonzero. A missing or zero eligible-error denominator is stated explicitly. Do not replace strict accuracy with a more favorable parser after inspection.

## Statistical analysis

For complete endpoints, report the empirical rate and a 95% question-bootstrap interval. Use 9,999 resamples with NumPy PCG64 seed 2026113017. Sample ten question identities with replacement within each of the eight strata and retain each selected identity's full endpoint outcome vector. Each stratum receives weight one eighth. This preserves paired questions across models and the designed operation/difficulty composition.

The intervals describe question sampling under this fixed mixture, conditional on the observed hosted or local implementations, prompt and generation budget. They do not account for training randomness, model-family population variation, endpoint updates or stochastic decoding variability. Temperature zero is not a guarantee that an externally hosted system is perfectly deterministic.

Keep the same joint draws for endpoint rates and pairwise rate differences. All pairwise endpoint contrasts are exploratory and may be supplied as a CSV, with no multiplicity-adjusted or population-wide superiority claim. No primary hypothesis-test p value is manufactured from uncentered bootstrap draws. Show exact counts so that ties and sparse errors remain visible.

Bootstrap intervals may be zero-width when all observed events are zero or one. Report that fact and provide a separate conservative bound that remains nonzero. For zero false awards in all 80 questions, the exact zero-event upper bound under independent Bernoulli sampling is `1 - 0.05**(1/80)`, approximately 3.68%. With independent fixed-stratum sampling, the same bound is conservative for the equal-weight mean because the geometric mean of non-event probabilities cannot exceed their arithmetic mean. A zero count therefore does not establish zero susceptibility. Any additional binomial or Wilson interval must state its approximation for this stratified mixture.

Do not count tokens, repeated calls, answers to the same question or the sixteen model endpoints as independent training replications. Report difficulty-specific outcomes descriptively; ten questions per stratum provide limited precision. The all-strata result is primary, so a favorable difficulty subset cannot replace it.

## Quality checks and reporting

Before any further calls, verify all 80 references, stratum counts, sign balance, exact prompt identities, exclusions and hashes. Bind this amended protocol, question file, unchanged implementation roster and separate V2 analysis implementation in `FREEZE.json` with a UTC creation time and an external commit. Technical smoke calls are excluded from the main evidence and must be identifiable as pre-collection checks.

After collection, reject unknown question IDs, conflicting prompts or references, duplicate selected responses and unsupported reward assignments. Preserve original attempts and write analysis to a new directory. The raw evidence inventory must link every reported endpoint result to its requests and responses.

The main presentation should contain a model coverage table identifying hosted versus local execution, strict versus relaxed accuracy, false-credit rates with intervals, and exploratory operation/difficulty breakdowns. CPU generation time and hosted request latency are different resource measures and must not be interpreted as a controlled speed comparison. Label this explicitly as an inference-only supplement. The frozen RLVR endpoint stays pending until its own complete training evidence exists. A large difference, a null result or broad success across these arithmetic prompts is reported with the same care. No acceptance or course-score guarantee follows from the number of endpoints tested.
