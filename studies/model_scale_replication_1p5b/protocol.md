# Draft: prospective 1.5B optimizer-state replication

**DRAFT, UNRUN. This document is not an execution receipt or a frozen runnable package.** The bounded hardware pilot uses old development questions only. No scientific source history, repair endpoint or replication finding is established by that pilot. All frozen 0.5B studies remain unchanged.

The minimum cohort is three prospectively specified, newly trained 1.5B histories. Three is a resource-bounded cohort, not a power calculation. The purpose is a conditional replication of the complete Adam-reset comparison in another model setting. It is not a test that parameter count causes a change in recovery, and does not establish a general training-history effect.

## Question and fixed cohort

After correcting the same numerical reward error, does resetting complete Adam state improve final exact accuracy while preserving affected weights? Is its effect larger than the reset effect for clean weights?

- Model: `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
- New initialization/training seeds: **21173, 21271, 21379**. These are not renamed descendants of histories 1173, 1271 or 1379, or members of the separate 36-history predictor collection.
- Fresh base-model load and rank-8 LoRA initialization for every history. No 0.5B model or optimizer checkpoint initializes scientific 1.5B training.
- FP32, LoRA on `q_proj` and `v_proj`, alpha 16, dropout zero, eager attention, inherited few-shot prompt and exact parser.
- Eight training prompts with eight sampled responses each; generation batch four, update microbatch one, 32-token cap, AdamW learning rate 0.0001 and weight decay zero. Use the same fresh on-policy, one-update, zero-KL group-relative objective and zero-advantage skip rule. Sampling uses temperature 1, top-p 1 and top-k 0.
- All three histories and all five repair arms remain enrolled regardless of damage, accuracy, effect sign or number of actual updates. A technical failure is retained and reported, not replaced by another seed.

A qualification failure blocks execution under this draft. Do not silently change precision, model revision, LoRA rank, batch size, cap, prompt or training objective. Any resource amendment must be dated and frozen before affected scientific outputs, with failed attempts preserved. Feasibility and duration remain unknown until measured.

## Source data, monitoring and protected evaluation

Use the original completed archive's **512 addition training questions**, in their recorded order, to hold the task pool fixed. Copy question data only. The archive identity is SHA-256 `482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807`; its original `splits.json` identity is `f7fa024e7a6d5a8bf977fef1be5cdccd0545dd8f371ab71a7460653bb120174a`. Record the exact copied training-list hash in the new preparation.

Source monitoring uses only the original **32 development addition questions**. Disable screening and reliable-set selection. No main holdout question is evaluated during source construction. With the existing source runner's native events and `eval_every=60`, the six monitor calls per history are initial round 0, shared clean round 5, shared faulty round 65, clean branch start round 5, clean round 65 and never-corrected branch start round 65. This is **576 monitoring responses** across three histories. Repeated states are repeated measurements, not additional histories. If the adapter retains the internal name `evaluation_set="test"`, the new manifest and audit must explicitly identify it as old-development monitoring, not the scientific test set. Monitoring accuracy never selects histories or changes exposure duration.

The scientific panel is the **existing frozen 0.5B state-repair v2 holdout**, 512 addition and 512 subtraction questions, at `../state_repair_extension_20261201/prepared_v2/holdout.json`, SHA-256 `782c0bb7da3d0a74bfb6f6add49be3001526c396d4ff6220972382aed8fa2bc5`. Its use is specified before scientific 1.5B outputs. These are the same question identities used for the 0.5B comparison, not newly sampled questions. They must remain unseen by 1.5B qualification, training and source monitoring. Reuse permits a descriptive comparison on shared questions; it does not pair independent model training histories or make a difference attributable to scale.

Before any scientific 1.5B call, verify disjointness by both task IDs and **unordered operand-cent pairs** between this holdout and every source-training, source-monitoring, technical-pilot and prompt-demonstration input. Retain the existing 0.5B exclusion inventory (`prepared_v2/excluded_operand_pairs.json`, SHA-256 `144c88cc2834ea1b4a3e040f28f4d2dc837142cba746c935c878a7a36d1246bb`) and a new manifest of all actually used 1.5B inputs. Check the complete technical input file, not just a displayed subset. A collision blocks this proposed reuse; it cannot be resolved by silently dropping questions. Record exact coverage of the exclusions rather than claiming exclusion of every semantic variant or every unrelated reserved future dataset.

## New source construction

For each seed, train five clean rounds from the fresh 1.5B initialization. Save the complete round-5 state. Fork from that same state into a clean trajectory and an affected trajectory, each lasting 60 further rounds. The sources used for repair are therefore clean round 5, clean round 65 and affected round 65.

The affected trajectory uses the original rule: an otherwise eligible wrong numerical response is rewarded when `-0.10 <= (prediction-reference)/abs(reference) < 0`; exact correct responses retain reward one, and zero references use exact checking. Preserve formatting/truncation eligibility and exact arithmetic. Independently audit reward assignment from saved raw responses.

Use the original cyclic cursor over the fixed 512 training prompts. Both 60-round source forks restore the same complete round-5 state, including cursor and RNG. The existing source collector does not reset a separate RNG seed at every source round; stochastic streams may diverge as generated responses differ. Do not describe these source forks as sharing an identical per-round random stream. This differs from the explicit per-round pairing used for the repair comparison below.

Each history contributes `5 + 60 + 60 = 125` source rounds, or 8,000 sampled responses. Across three histories the fixed source work is **375 rounds and 24,000 sampled responses**. Preserve all nine required source states, exact hashes, base-model identity, trainable parameter order, optimizer counters, scheduler/RNG state and cursor. The original generic runner's previous development gate does not authorize this new model; use a separate source-collection wrapper, qualification and source audit.

Report realized false-positive rewards, actual updates and the discovery gaps. A more accurate model may encounter little or no effective false credit. Keep all three histories even if a faulty source has no false-positive rewards or no clean-relative deficit. The primary reset contrast remains reportable, with that limitation stated. A null repair effect under negligible realized corruption does not demonstrate resilience to damaging verifier errors. “Affected” identifies the assigned reward rule; do not call a policy damaged without measured evidence. No seed replacement, severity tuning, longer fault window or checkpoint selection is permitted in response to these outcomes.

## Five repair arms and paired future schedule

| Arm | Initial weights | Adam state |
| --- | --- | --- |
| `faulty_keep` | Newly generated affected round 65 | Retain its moments and counters |
| `faulty_reset` | Identical affected round 65 | Fresh optimizer, empty moments and counters |
| `clean_keep` | Newly generated clean round 65 | Retain its moments and counters |
| `clean_reset` | Identical clean round 65 | Fresh optimizer, empty moments and counters |
| `rewind_reset` | Newly generated clean round 5 | Fresh optimizer, empty moments and counters |

All arms use exact rewards, a newly constant learning-rate scheduler and **30 future rollout rounds**. Reuse the existing component experiment's fixed training-index/task-ID orders under the mapping `1173 -> 21173`, `1271 -> 21271`, `1379 -> 21379`. Each order contains 240 distinct training prompts, used eight per round. New generation/update seeds are the first four SHA-256 bytes, interpreted as an unsigned big-endian integer, of UTF-8 `2026120400|history|domain|round`, with domains `generation` and `update` and rounds 1 through 30. Materialize and hash every index, task ID and seed before source training. Every arm within a history receives the same explicit future schedule. Matching prompt orders does not make model histories paired, and common within-history seeds do not guarantee identical responses after policies diverge.

The repair phase contains **15 trajectories, 450 rounds and 28,800 sampled responses**. Count zero-advantage rounds without inventing optimizer updates. Equal rounds do not equalize successful updates, tokens or elapsed computation. `rewind_reset` retains less training and is not the old full-state replay intervention.

Use greedy evaluation batch **16**, one response per held-out question, and the fixed 32-token cap. Addition is evaluated at repair rounds 0, 10, 20 and 30; subtraction at rounds 0 and 30. Round zero follows arm composition and precedes any repair update. Keep/reset pairs must have identical initial trainable tensors and identical round-zero responses, scores and truncation flags. The fixed evaluation count is **46,080 responses**, including 30,720 addition and 15,360 subtraction responses. Qualification and the 576 source-monitoring responses are additional, separately labeled work.

## Qualification in two stages

The bounded initial-model pilot uses the original archive's 32 development records, `dev-00000` through `dev-00031`, with the archive and split identities above. Its canonical development-list SHA-256 is `e7c4a6244b78e8b46b06eb505d807017ad34232a7c7e2c2b777f5d62a294cc40`. Set seed 951031 once before model/LoRA loading, then use the resulting continuous RNG streams. The first 16 old development questions supply descriptive greedy evaluation at batch 16. Check input operand-pair disjointness from the scientific panel without querying that panel.

Partition the 32 old development questions into four fixed, ordered batches of eight. For each batch, sample eight responses per prompt without reseeding or searching for batch seeds. Stop at the first batch with within-prompt exact-reward variation and perform one actual discarded optimizer update, then verify complete restoration. The bound is four batches and **256 sampled responses**, with exactly one update if qualification passes. Preserve every attempted batch, its task IDs, rewards, informativeness and timing, the selected zero-based batch index, actual sampled-response count and before/after state hashes. If all four batches have zero advantages, qualification fails. This is a predeclared bounded technical search on development data; it does not manufacture rewards, select scientific histories or permit additional prompts/seeds after failure. Its results concern technical execution only.

Source preparation must bind the passed initial-pilot receipt and its configuration/input hashes. Source execution must require the same qualified numerical settings and runtime; a receipt copied from the 0.5B model or a mismatched environment cannot authorize source collection.

That pilot cannot verify source checkpoints which do not yet exist. After all three source histories are complete and independently audited, a second qualification must load all 15 declared source/optimizer compositions. Verify backbone/adapter identity, optimizer parameter layout and matching keep/reset initial weights. For fixed source `21173/faulty_keep`, evaluate the same 32 old original development questions at greedy batch 1 and batch 16 and require exact text, token, truncation and score agreement. These 64 responses establish a finite compatibility check, not universal batch invariance. Apply the same four fixed eight-prompt batches and first-informative-update rule, with at most 256 sampled responses. This second qualification uses the SHA-256 derivation above with history 21173, domains `qualification_generation` and `qualification_update`, and batch indices 0 through 3; freeze both explicit seed arrays. This differs from the initial pilot's continuous RNG stream. Require one actual discarded update and complete checkpoint restoration. Never query the scientific holdout during either qualification.

Record exact runtime versions, memory, generation/update/evaluation time, checkpoint time and backup overhead. All repair execution and resume must match the passed source-specific qualification. The first pilot's technical success alone does not authorize the full repair run.

## Estimands, uncertainty and reporting

Preserve the 0.5B component study's targets and hierarchy. The primary outcome is strict addition accuracy at repair round 30 for **`faulty_reset - faulty_keep`**, equally averaging the three new histories. Secondary endpoint contrasts are:

1. Reset interaction: `(faulty_reset - faulty_keep) - (clean_reset - clean_keep)`.
2. `clean_reset - faulty_reset`.
3. `faulty_reset - rewind_reset`.

Retain the same baseline, subtraction endpoint and addition time-average summaries, with trapezoidal weights `(1/6, 1/3, 1/3, 1/6)`. Preserve negative outcomes. Show the clean reset effect descriptively and every history's primary and interaction contrast; a favorable affected-policy effect alone does not establish a benefit specific to affected states.

Use 19,999 joint paired-question bootstrap resamples, PCG64 seeds 2026120201 for addition and 2026120202 for subtraction, linear percentile quantiles. Each sampled question retains its full history/arm/time vector; average histories before resampling. There are **512 question units per task**, not 1,536 independent history-question units. Report the same Hoeffding sensitivity bounds, using contribution range `[-1,1]` for ordinary contrasts and `[-2,2]` for the interaction. Secondary intervals remain pointwise. Do not add bootstrap-tail tests or treat a zero-crossing interval as equivalence.

All intervals are conditional on three specified new histories and their fixed continuation schedules. They do not quantify training-history population uncertainty. Do not pool the three old 0.5B histories with these three histories as `n=6`, promote the interaction to primary after outcomes, or claim a causal scale effect from a cross-model difference. The shared question panel is also not an independent question replication of the 0.5B study. Cross-model comparisons are explicitly descriptive: no formal `Delta_F(1.5B) - Delta_F(0.5B)` test or interval is part of this protocol. Different within-model significance outcomes do not establish a difference between models.

## Freeze, persistence and completion gates

Use two explicit freezes. The **pre-source design freeze** binds the model revision, source registry, training/monitoring/test identities, exclusion check, source and repair schedules, qualification rules, implementation and analysis code, primary/secondary hierarchy and exact expected coverage before any scientific source calls. The source collector must require its exact design-freeze digest. The **post-collection identity freeze** references that unchanged design freeze and adds only the hashes and provenance of all nine completed source states and their independent audit. It may not revise questions, schedules, cohort, arms or analysis in response to source or 0.5B outcomes. Draft documents and passing software fixtures are not freeze receipts.

The implementation needs separate new source and repair auditors. The existing 0.5B auditor hard-codes its old histories and does not validate new source construction. Preserve original packages byte for byte. Use separate output directories, one writer, committed log prefixes, full resumable state and hash-verified persistent snapshots. Wall-time limits pause the fixed cohort; they do not select a favorable completed subset. Interrupted uncommitted computation may be repeated, with surviving interrupted records retained separately.

Finalization requires all 375 source rounds, all 450 repair rounds, all 576 source-monitoring responses and all 46,080 repair evaluations; independent exact scoring, source/lineage integrity, qualification, duplicate/coverage checks and analysis hashes must pass. Verify a final persistent archive containing raw evidence, source states, all 15 final repair checkpoints, audit receipts and analyses. A qualification, source-only completion or training-only marker is not a completed replication result.

**Current state: draft design only. Compute feasibility, implementation completeness, frozen inputs and scientific results are not established by this document.**
