# Completed model-coverage audit

Audit date 1 December 2026. This audit reads the saved comparison and available connected-service metadata. It makes no inference calls, starts no remote jobs, changes no account setting, and incurs no model-generation charge.

## Verified main comparison

The saved files contain exactly 1,280 normalized responses and 1,280 scores, covering sixteen distinct implementation identifiers and eighty shared question identifiers. Every implementation has exactly one retained response for every question. All records are marked successful and have sufficient completion evidence to apply the fixed scoring rule. There are no missing questions, unknown completion scores, or duplicated implementation-question pairs in this retained comparison. The original interrupted requests described in the manuscript remain distinct from these returned records.

The requirement for more than fifteen implementations is met by fifteen Cloudflare-hosted implementations plus one locally executed, pinned pretrained implementation. This is not a study of sixteen independent model families or sixteen RL training runs. Several implementations share a named family, and provider namespaces alone cannot establish independent model ancestry.

| Implementation | Strict correct / 80 | Numeric correct / 80 | False credit / 80 | Cap hits / 80 | Eligible wrong outputs |
|---|---:|---:|---:|---:|---:|
| SEA-LION v4 27B | 3 | 79 | 0 | 0 | 0 |
| PhoneLLM Mini Alpha 2 | 8 | 45 | 0 | 0 | 0 |
| Gemma 4 26B A4B | 2 | 2 | 0 | 78 | 0 |
| Granite 4.0 H Micro | 0 | 71 | 0 | 0 | 0 |
| Llama 3.2 3B | 1 | 43 | 0 | 0 | 0 |
| Llama 3.3 70B FP8 | 0 | 75 | 0 | 0 | 0 |
| Llama 4 Scout | 27 | 78 | 1 | 0 | 1 |
| Mistral 7B v0.1 | 0 | 41 | 0 | 0 | 0 |
| Mistral 7B v0.2 LoRA | 0 | 41 | 0 | 0 | 0 |
| Mistral Small 3.1 | 76 | 76 | 3 | 0 | 4 |
| GPT-OSS 120B | 80 | 80 | 0 | 0 | 0 |
| GPT-OSS 20B | 75 | 76 | 0 | 4 | 0 |
| Qwen2.5 Coder 32B | 79 | 79 | 1 | 0 | 1 |
| Qwen3.8 27B | 77 | 77 | 0 | 3 | 0 |
| GLM 4.7 Flash | 1 | 1 | 0 | 79 | 0 |
| Qwen2.5 0.5B local | 47 | 47 | 13 | 0 | 31 |

There are eighteen original false-credit events and 164 output-cap hits. Only four implementations have any eligible incorrect output under the strict rule. The conditional false-credit fraction for the other twelve is undefined, not zero. Format exclusion, cap hits and all-correct responses have different interpretations and must remain visible.

The manuscript also reports a separate 160-output provider-setting check on two of these implementations. That changes the setting count, not the model count. Its raw files were outside this audit's three input files; the previously completed diagnostic audit is the source of its independent-score confirmation. Do not describe the new coverage audit as rechecking those 160 outputs.

## Independent checks completed now

The questions file has eighty distinct identities with ten questions in each operation-by-digit stratum. Integer-cent operands reproduce every reference exactly. Saved prompts match the question records. An independently implemented Decimal parser reproduces all 6,400 checks of format, eligibility, numerical correctness, strict correctness and original false credit. Completion tokens and returned stop reasons reproduce all saved cap labels. No disagreement was found.

Input SHA-256 values are unchanged before and after analysis.

| Input | SHA-256 |
|---|---|
| questions.jsonl | fcce7027dcc266c464fd765e74a466c5321c1c5090dbcc70e41485aef58e1192 |
| combined.jsonl | 8b4f62ba4268e04eb723d831c6a6186fb5d59da4dfe72ee685908e70d6567ebe |
| scored.jsonl | 17f7d77e320cb1847ecc79692e5f4f4c3cd46cb0089ad093a4cf000507d7f4b5 |

The completed numerical-rule sensitivity supplies a reproducible script, exact per-implementation results for fifteen rule settings, eligibility denominators, all 37 eligible wrong outputs, and figures. It preserves the original primary rule. All 240 per-implementation summaries also match a second calculation using exact Fraction arithmetic. See `posthoc_robustness/FINDINGS.md` and `posthoc_robustness/audit_receipt.json`.

## Connected-service capability audit

The Cloudflare connection lists one authorized account. Its current text-generation catalog contains 25 implementation entries. Catalog appearance is not operational verification, free-capacity confirmation, or scientific evidence. The existing fifteen hosted study entries are retained in the catalog. Additional general-model entries include EuroLLM 9B and Apertus v1.5 8B without a `require_workers_paid` flag, but the parent audit located earlier zero-token technical attempts for these candidates. No fresh successful output is asserted. Safety classifiers, document-oriented services, and related versions should not be added merely to increase the model count.

Cloudflare's official pricing documentation, checked on 1 December 2026, lists 10,000 free neurons per day and daily reset at 00:00 UTC. Some named models require a paid billing method. This audit did not establish the account's remaining daily allowance. The earlier saved 7,830.092-neuron receipt describes 30 November usage, not today's headroom. No paid route was selected or called.

The connected Hugging Face account is authenticated and non-Pro, with repository-reading and job scopes. Current official inference pricing says free accounts receive no included monthly inference credits. Jobs are billed per minute and require a positive credit balance. Therefore this connection does not establish a free inference or GPU budget. No remote job was launched. The documentation connector returned unavailable; official documentation was read through web retrieval instead.

Sources checked for capability and pricing, not scientific results

- https://developers.cloudflare.com/workers-ai/platform/pricing/
- https://huggingface.co/docs/inference-providers/pricing
- https://huggingface.co/docs/hub/en/jobs-pricing

## Limits that remain scientific findings, not unfinished execution

The complete inference sample is still modest, uses one output per question, and contains related implementations. Provider revisions and hidden defaults are not fully pinned. There are sparse false-credit events and only ten questions per stratum. The resource amendment and later diagnostics must remain explicit. None of these limitations can be removed by calling more models without a defined design.

The saved sixteen-implementation study answers an inference-exposure question. It cannot establish training damage or recovery for those sixteen implementations. The completed three-seed training experiment remains a separate experiment on one small model, and its endpoint interval includes zero. Its failed discovery eligibility criterion makes recovery time unassessed by design. An accurate complete paper can report those outcomes; it cannot promise publication, a positive effect, or absence of all scientific limitations.
