# Prospective optimizer-state repair extension

Protocol version 2, 1 December 2026. This is a separate conditional experiment, not a replacement for either completed study. Version 1's qualification generated32 old-development greedy responses,64 sampled training responses and1 discarded optimizer update, with zero fresh-held-out responses. It passed actual-update and complete-restore checks; its timing projected about4.9 hours before margin. This compute-only amendment changes evaluation batch 16 to128 and adds a batch-equivalence qualification. All questions, training schedules, histories, arms, training settings, endpoints and analysis are unchanged. Preserve version 1 and its qualification evidence. Preparation binds the amended protocol, configuration and source before version 2 qualification or fresh outputs. Technical qualification and study outputs remain separate. No favorable result is required.

## Question and scope

After correcting a systematic reward error, does clearing Adam state improve final accuracy while preserving the affected policy weights? A second question is whether any reset effect differs between affected and clean policies. The completed full-state comparison cannot isolate this question because it jointly changes weights, optimizer history, random state, data position, and retained training depth.

Optimizer resetting is an existing intervention. Asadi, Fakoor, and Sabach (2023) study resetting optimizer state in deep RL. Ellis et al. (2024) study Adam's behavior under nonstationarity and introduce Adam-Rel, which changes the timestep used for bias correction while retaining moment information. The present study implements neither a new optimizer nor Adam-Rel: it tests a complete Adam-state reset after verifier correction, with clean-policy reset controls. A benefit, null effect, or harm is scientifically admissible. These prior results do not establish the outcome in this RLVR setting, and they do not justify assuming that complete reset is generally beneficial.

This extension uses the existing histories 1173, 1271, and 1379. Their selection followed earlier results. Fresh questions and new continuations do not make these independent new training histories. All uncertainty reported here concerns question sampling conditional on these selected histories and the fixed new continuation schedules. This experiment alone cannot support a population claim over training seeds, tasks, models, or verifier faults.

## Immutable sources and five arms

Use the original Qwen2.5-0.5B-Instruct revision `7ae557604adf67be50417f59c2c2f167def9a775`, FP32 computation, rank-eight LoRA configuration, parser, prompt, and generation settings. For each history, preserve the original round-65 never-corrected checkpoint, round-65 clean checkpoint, and complete round-5 clean checkpoint. Validate file bytes and hashes and compatibility of base revision, frozen backbone, adapter configuration, trainable parameter names/shapes, and optimizer parameter order before composition.

| Arm | Policy weights | Adam state |
| --- | --- | --- |
| `faulty_keep` | Original faulty round 65 | Retain original faulty moments and Adam counters |
| `faulty_reset` | Same faulty round 65 | Fresh optimizer, empty moments and fresh counters |
| `clean_keep` | Original clean round 65 | Retain original clean moments and Adam counters |
| `clean_reset` | Same clean round 65 | Fresh optimizer, empty moments and fresh counters |
| `rewind_reset` | Original clean round 5 | Fresh optimizer, empty moments and fresh counters |

All five arms use exact rewards in the extension. All use a newly created constant learning-rate scheduler at 0.0001; no old scheduler is restored. A retained Adam step counter is distinct from the new rollout-round counter. This is an optimizer-state reset intervention, not an isolated momentum intervention: Adam's second moments and bias-correction counters also change.

The runner writes `source_checkpoint_identity.json`, records the source of every state component, and retains hashes of immutable inputs. It must verify matching initial policy weights within each keep/reset pair. The fifth arm is a weight rewind with a fresh optimizer and common future schedule; it is not the earlier full-state rollback intervention.

## Common future prompts and randomness

Master schedule seed: 2026120200. Domain-separated schedule seeds are derived deterministically from SHA-256 of the master seed, history ID, and domain (and round where relevant), with the derivation implemented in the frozen preparation source. Store the resulting schedules and integer seeds explicitly so reproduction does not depend on a prose interpretation of string encoding.

For each history, make a new deterministic permutation of the original 512 training prompt IDs and use its first 240 prompts, eight per round. Every arm in that history receives exactly that ordered schedule. Do not use the source checkpoint's data cursor. Use separate fixed per-history/per-round seeds for generation and for the update, identical across arms within a history. Reset each stream immediately before its corresponding operation. Evaluation preserves training RNG state. Common random seeds are a pairing device; different policies can still generate different responses.

Each arm runs 30 additional rollout rounds, eight prompts per round and eight sampled responses per prompt, with the inherited 32-token cap, generation batch four, and update microbatch one. A round counts even if no optimizer update occurs. The original rule skips an update when all groups have zero advantage. Report actual updates, generated tokens, and measured times; equal rounds are not equal token or wall-time compute. There are 15 trajectories and 450 scheduled branch-round records.

## Fresh held-out evaluation

Generate 512 addition and 512 subtraction questions, using question seed 2026120203. Exclude operand pairs in the complete recovered original inventory and the completed late study's training and evaluation inventory, including its fresh holdout. Preserve the exclusion inventory, all sources used to build it, generated question IDs, exact gold values, and hashes. Training prompts and held-out questions must remain disjoint under the declared operand-pair identity rule.

Addition is evaluated at new rounds 0, 10, 20, and 30; subtraction at 0 and 30. Use one greedy response per question and fixed evaluation batch 128. The same question IDs and gold values are used across all arms and histories. All responses, formatting failures, and truncations are retained. Strict correctness remains the primary score. No question screening or history exclusion is allowed after new outputs are seen.

Round zero is after each arm's state composition and before its first update. At round zero, `faulty_keep` and `faulty_reset` must have identical evaluation text, strict scores, and truncation flags; the same applies to `clean_keep` and `clean_reset`. A mismatch is a technical failure requiring investigation, not a result to discard selectively. Complete evaluation coverage is 46,080 records: 30,720 addition and 15,360 subtraction.

## Technical qualification after freeze

Before the complete run, load all declared source/optimizer combinations, then use the fixed faulty source for history 1173 for timing. Evaluate the32 original development prompts with batch 16 and four repetitions of those same prompts in a full batch 128. Every repeated response must match its batch 16 baseline in text, response token IDs, input IDs, truncation, generated-token count, finish reason and exact score. Any mismatch or memory failure stops qualification with no fallback and no fresh-held-out evaluation. This checks a finite old-development set, not universal batch invariance. Then execute one full eight-prompt, eight-response training round on the first eight original development prompts. Discard the qualification's modified policy state and reload immutable source checkpoints for the study. Qualification must not query new held-out questions. Record all 160 greedy and64 sampled responses, runtime, memory, settings and a conservative projection using measured batch 128 throughput. If resources are insufficient, report the blockage or prepare a newly documented study before execution; do not drop arms, histories, checkpoints or questions because of their observed results.

The fixed qualification round must execute an actual optimizer update. If all advantages are zero, qualification fails visibly; the runner does not substitute favorable development prompts. After its discarded update, save a checkpoint, deliberately disturb the disposable state, and verify exact restoration of trainable tensors, optimizer and scheduler state, RNG streams, cursor and update count before declaring qualification passed. Study logs remain local; each committed five-round checkpoint is preserved in a dedicated persistent ZIP with hash readback and a latest-snapshot receipt. The two most recent snapshots are retained. A technical wall-time interruption pauses the fixed schedule and can resume it; it does not select partial results for reporting.

## Primary and secondary estimands

The primary estimand is `faulty_reset` minus `faulty_keep` strict addition accuracy after 30 additional rounds, equally averaging the three existing histories. A positive value favors resetting Adam state while retaining affected weights.

Prespecified secondary endpoint contrasts are:

1. Reset interaction: (`faulty_reset` minus `faulty_keep`) minus (`clean_reset` minus `clean_keep`). This distinguishes a reset benefit specific to the affected trajectory from a generic reset benefit.
2. Matched-round weight comparison: `clean_reset` minus `faulty_reset`. Both optimizers start fresh, but their policy histories differ. The contrast concerns the consequence of the assigned prior reward histories, not a particular internal mechanism.
3. Retained versus early weights: `faulty_reset` minus `rewind_reset`. This is an operational weight-source comparison; it does not separate training age from faulty exposure.

Report these four contrasts at round zero and for subtraction at rounds zero and 30 as secondary descriptive comparisons. Also report addition time-averaged accuracy contrasts using trapezoid weights `(1/6, 1/3, 1/3, 1/6)` over rounds 0, 10, 20, and 30. This trajectory summary includes initial-state differences. Do not replace the primary endpoint with a favorable secondary outcome. No recovery-threshold claim or new recovery gate is part of this extension.

## Conditional uncertainty and analysis integrity

For each question, keep its complete history/arm/checkpoint vector together. Average the contrast over the three histories before resampling question identities. Use 19,999 NumPy PCG64 bootstrap resamples, seed 2026120201 for addition and 2026120202 for subtraction, with linear 2.5% and 97.5% quantiles. Use the same question resamples for all metrics within a task. The sampling units are 512 question IDs, not 1,536 independent history-question observations. Bootstrap intervals are conditional on the selected source histories and new continuation schedules and use the independent-question approximation. They do not capture new training-history or sampling-seed uncertainty. A zero-width bootstrap interval is not proof of certainty or equivalence.

Also report a 95% Hoeffding sensitivity interval. If an individual question contribution lies in `[a,b]`, the unclipped half-width in percentage points is `100 * (b-a) * sqrt(log(40) / (2 * 512))`. Ordinary paired contrasts have range `[-1,1]`; the reset interaction has range `[-2,2]`. The normalized time-average has the same bounds. These conservative intervals may be wide and cross zero. That is an expected limitation of this design, not a reason to change the sample size after outcomes. Secondary intervals are pointwise, without a familywise significance claim. No bootstrap-tail p-values or pooled independent-observation tests are used.

Report each history's contrast descriptively. Retain all three histories regardless of effect sign or baseline damage. The analyzer rejects missing or duplicate records, incorrect schedules, nonboolean strict scores, mismatched IDs or gold values, inconsistent round-zero keep/reset predictions, and absent checkpoint-identity documentation. Hash inputs before and after analysis. Independently rescore raw text with the exact numerical/format rules before substantive interpretation; analysis of recorded strict scores is not itself an independent scoring audit.

Analysis requires a manifest with status `completed` and a separately written independent-audit receipt with status `passed`, zero errors, and SHA-256 bindings to every scientific file consumed by the analyzer. The receipt's audit-source hash must match `run/source_bundle/audit_component_repair.py`. Pass the receipt explicitly using `analyze_component_repair.py --run RUN --out ANALYSIS --audit AUDIT_RECEIPT`; the audit receipt may be outside the immutable raw run directory. The analyzer rechecks receipt and input hashes before accepting its outputs. A missing, failed, stale, or mismatched audit blocks analysis.

## Interpretation and publication boundary

The existing course poster and completed evidence remain unchanged. This extension can test whether an optimizer reset changes conditional recovery and whether that effect differs from a clean-policy reset. It cannot by itself establish broad superiority of an intervention or a new general repair algorithm. A stronger publication would require a separately frozen replication on fresh histories and prospectively selected additional faults or models. None should be selected because the present results are favorable.

## Primary literature defining the novelty boundary

1. Kavosh Asadi, Rasool Fakoor, and Shoham Sabach. 2023. *Resetting the Optimizer in Deep RL: An Empirical Study*. Advances in Neural Information Processing Systems 36. https://papers.nips.cc/paper_files/paper/2023/hash/e4bf5c3245fd92a4554a16af9803b757-Abstract-Conference.html
2. Benjamin Ellis, Matthew T. Jackson, Andrei Lupu, Alexander D. Goldie, Mattie Fellows, Shimon Whiteson, and Jakob N. Foerster. 2024. *Adam on Local Time: Addressing Nonstationarity in RL with Relative Adam Timesteps*. Advances in Neural Information Processing Systems 37. https://papers.nips.cc/paper_files/paper/2024/hash/f2733d3b0dde1d74995f35a9cf442d38-Abstract-Conference.html
