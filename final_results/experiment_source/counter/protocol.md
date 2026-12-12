# Draft protocol: Adam moments versus counters after verifier correction

**DRAFT, UNRUN. No mechanism-extension result or completed registration is claimed.** This is a separate nested extension to the ongoing three-history 1.5B study. It must not change the frozen 0.5B or 1.5B studies, their endpoints, enrolled arms or analyses. The editable document becomes a prospective specification only when the final protocol, executable code, analysis, inputs and stopping rules are frozen with an auditable timestamp and digest.

## Motivation and timing boundary

The hypothesis is informed by the completed 0.5B result: its primary final-addition comparison was inconclusive, while its prespecified secondary four-check accuracy average favored full Adam reset. This extension is therefore **post hoc with respect to the 0.5B findings**. It does not make that secondary finding the original primary result or establish that a benefit disappeared at the endpoint.

The intended new question is: **Does removing stored Adam moments improve the repair-period accuracy average beyond resetting Adam counters, and is that additional effect larger after faulty than clean reward history?**

At the latest execution status supplied for this draft, the 1.5B study was collecting source histories and had generated no repair outcomes. Before calling this extension prospective, preserve a dated record of what source information and 0.5B findings were already known, and freeze this specification and its code **before any 1.5B repair outcomes are inspected and before any counter-only scientific calls**. Record actual execution and inspection boundaries rather than inferring them from a file date. If that boundary has already been crossed, retain the extension as explicitly exploratory; do not backdate its status. The original 1.5B primary remains final addition accuracy for full reset minus retention.

Commit to all extension arms regardless of the eventual parent-study effect signs. A null, negative or technically interrupted result remains part of the record. No extra seeds, severity adjustments, longer exposure, alternative endpoint or favorable checkpoint selection is permitted after outcomes.

## Cohort, parent comparators and added work

Use exactly the ongoing 1.5B source histories **21173, 21271 and 21379**, model `Qwen/Qwen2.5-1.5B-Instruct` revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The cohort size and maximum size are both three. These are newly generated histories in the parent study, but **not new independent histories for this extension**.

The parent creates each history from a fresh model/adapter initialization, five clean rounds and paired 60-round clean/faulty continuations. Use its immutable **clean65 and faulty65 source checkpoints**, not the final repaired checkpoints. Keep all histories even if actual false-positive reward exposure or measured damage is negligible. Report realized exposure and baseline gaps; faulty assignment alone is not proof of damage.

For each history and source phase, report actual successful optimizer updates, mixed-reward groups, nonzero advantages and false-positive rewards. Recompute assigned and exact-reward group advantages from the saved source responses, including counts of falsely rewarded responses with positive versus zero assigned advantage and groups whose exact-reward variation collapses under the faulty rule. Under group-relative training, accepting every response gives all responses zero advantage; falsely accepted responses need not receive positive learning weight. Such a scoring change can also suppress an informative group. Neither raw false-reward counts nor these retrospective coefficient calculations establish a particular parameter change, gradient magnitude or poisoned optimizer state. These are descriptive diagnostics on retained data, not enrollment criteria or new primary endpoints.

| Prior source | Retain Adam | Counter-only reset | Complete reset |
| --- | --- | --- | --- |
| Faulty round 65 | Reuse parent `faulty_keep` | New `faulty_counter` | Reuse parent `faulty_reset` |
| Clean round 65 | Reuse parent `clean_keep` | New `clean_counter` | Reuse parent `clean_reset` |

The parent `rewind_reset` trajectories remain preserved and reported in the parent study. They are outside this component comparison. Reusing the four comparator arms is justified only by exact source and execution matching; it does not create a second independent replication.

| Quantity | Additional counter-only work | Six-arm comparison, including reused comparators |
| --- | ---: | ---: |
| Source histories | 0 new; same 3 | 3 |
| Repair trajectories | 6 | 18 |
| Scheduled repair rounds | 180 | 540 |
| Sampled training responses | 11,520 | 34,560 |
| Scientific evaluation responses | 18,432 | 55,296 |

The parent and extension together execute 21 distinct repair trajectories, 630 repair rounds, 40,320 sampled repair responses and 64,512 scientific evaluations, including the three parent rewind trajectories. Do not add reused records a second time when reporting total computation. The parent source collection and all technical qualification are separate work. These counts are a resource description, not a statistical power justification or a completion-time promise.

## Exact counter-only intervention

For each new arm, first restore the same trusted source policy and complete AdamW state as its corresponding parent keep arm. Verify source bytes, base revision, adapter configuration, frozen-backbone identity, trainable parameter order, optimizer parameter mapping and hyperparameters before composition.

Then change **only the existing per-parameter Adam `step` values to zero**. Preserve the representation, dtype, device and shape observed in the qualified source. For scalar step tensors, zero in place on the loaded in-memory optimizer state. An unsupported representation must stop qualification rather than trigger an unrecorded conversion. Preserve `exp_avg` and `exp_avg_sq` bit for bit; missing optimizer states remain absent. Do not replace the optimizer with an empty optimizer, manufacture moment tensors, reset gradients as a substitute for state composition, or overwrite the immutable source checkpoint.

The current design is non-AMSGrad AdamW with weight decay zero. Require the same `betas`, `eps`, weight decay, `amsgrad`, `maximize`, implementation flags and parameter groups as the parent. Unexpected optimizer modes are a technical failure requiring an explicit pre-execution amendment, not permission to discard an extra state tensor.

As in the parent, every arm uses learning rate 0.0001 and a newly constant scheduler. Do not reset the model, choose a different future data cursor, alter gradient clipping or change sampling to induce an update. Record the historical `source_optimizer_step` separately. Set the extension's new successful-update counter to zero, log it separately from rollout rounds, and retain a per-parameter Adam-counter inventory. The first actual update uses Adam timestep one with inherited moments. A skipped zero-advantage round must not increment Adam counters.

This deliberately combines old moments with fresh bias-correction counters. It changes bias correction and effective update magnitude; it is not a neutral restart. Full reset minus counter-only reset measures the joint removal of first and second moments **conditional on reset counters**. It does not isolate first from second moments, prove that remembered gradients were erroneous, identify a universal mediation mechanism, or separate all interactions between moments and counters.

## Matching, qualification and execution

The counter arms must use the parent's exact source hashes, numerical environment, FP32 rank-8 adapter, model/tokenizer identities, prompt/parser, group size eight, eight prompts per round, 32-token cap, generation batch four, update microbatch one, learning rate, clipping and one-update objective. Reuse the already frozen per-history training indices, task IDs and generation/update seeds for all 30 repair rounds. Do not generate a new future schedule for the added arms.

Reuse the parent's exact 512-addition/512-subtraction holdout, SHA-256 `782c0bb7da3d0a74bfb6f6add49be3001526c396d4ff6220972382aed8fa2bc5`. Greedy evaluation batch is 16. Addition checks remain at rounds 0, 10, 20 and 30; subtraction at rounds 0 and 30. Parent and new raw files remain separate, with every reused row bound to its original study, arm, history, question, checkpoint and raw-file hash.

Before counter-arm scientific evaluation, load and verify all six source/counter compositions on the frozen old-development pool only. On the fixed history-21173 faulty65 composition, validate an actual discarded update and full restoration, including retained moments and newly reset counters. The bounded update qualification uses the four fixed groups of eight original development prompts, in order, with at most 256 sampled responses and one actual update at the first informative exact-reward batch. Preserve every attempted batch; fail if all four are uninformative. Its seeds must be explicit in the extension freeze, using master 2026120402, history 21173 and domains `qualification_generation` and `qualification_update` for batch indices 0 through 3 under the parent's SHA-256 first-four-bytes/big-endian convention. No scientific holdout supplies qualification feedback.

After qualification, reload the immutable source states for scientific work. At round zero, each counter arm's weights and greedy text, token IDs, scores and truncation must exactly match the corresponding parent keep/reset pair. The first scheduled training batch, before any update, must also reproduce the corresponding parent's sampled responses under the same weights and RNG seed. A mismatch is a technical failure to preserve and investigate, not a reason to select another arm or question. These checks provide finite compatibility evidence, not universal equivalence across all future computations.

Use separate outputs and immutable input copies, one writer per run, five-round resumable commits and hash-verified persistent backups. Parallel work is permitted only in separately qualified environments with matching numerical settings and separate output/backup directories. It must not contend with or change the parent's active runtime. A second GPU is not assumed available, and this protocol authorizes no purchase. Reusing comparators requires the fixed environment match; a materially different execution environment needs a separately specified matched comparison rather than silent reuse.

Finish the parent cohort and its independent audit unchanged. The added arms may be scheduled independently once their source inputs and qualification are valid, but final extension analysis requires all 15 parent trajectories, all six added trajectories and both raw-audit receipts. Never present an early available subset as the final fixed-cohort comparison. Wall-time pauses preserve the schedule; surviving interrupted records and repeated uncommitted compute must be documented.

## Fixed primary and interpretation guard

Let `A[h,s,a,t,q]` be strict addition correctness for history `h`, source history `s` in `{F,C}`, optimizer treatment `a` in `{keep,counter,full}`, scheduled repair round `t` and question `q`. Define the weighted mean over rounds 0, 10, 20 and 30 using weights `(1/6, 1/3, 1/3, 1/6)`. Denote the resulting history/question contribution by `U[h,s,a,q]`.

The **single primary contrast** is the addition **time-averaged moment-removal interaction**:

`J_moments = mean_h,q[(U[F,full] - U[F,counter]) - (U[C,full] - U[C,counter])]`.

Its implementation selector is `task=decimal_addition`, `summary=time_averaged_accuracy`, `contrast=moment_interaction`. This is a new extension primary motivated by an earlier secondary result, not a revision of either parent's endpoint. “Time-averaged” here means a weighted average across four rollout-round checks; it is not elapsed-time averaging or time to recovery.

The prespecified **benefit guard** is the same-summary affected-policy simple effect:

`D_F = mean_h,q[U[F,full] - U[F,counter]]`, selector `contrast=moment_faulty`.

A statement that clearing moments yields a beneficial fault-conditioned advantage requires **both** the primary interaction and `D_F` to be positive with their prespecified 95% bootstrap lower bounds above zero. This conjunctive interpretation rule prevents a positive interaction caused only by greater harm to clean policies from being called beneficial repair. Otherwise report the interaction and simple effects without that benefit claim. The rule does not provide simultaneous coverage for all secondary results, and bootstrap uncertainty retains the assumptions stated below.

Prespecify the following six contrasts for every declared summary:

| Contrast name | Definition |
| --- | --- |
| `moment_faulty` | Faulty full minus faulty counter |
| `moment_clean` | Clean full minus clean counter |
| `moment_interaction` | `moment_faulty - moment_clean` |
| `counter_faulty` | Faulty counter minus faulty keep |
| `counter_clean` | Clean counter minus clean keep |
| `counter_interaction` | `counter_faulty - counter_clean` |

Addition summaries are baseline, endpoint and the specified weighted mean; subtraction summaries are baseline and endpoint. Apart from the stated primary and benefit guard, these are secondary pointwise comparisons. The full-reset interaction already reported by the parent can be displayed with its original provenance; algebraically it equals the two extension interactions at the point-estimate level. Do not add or subtract confidence-interval endpoints. Report all contrasts and all histories, including harmful effects and disagreement between histories. Do not declare equivalence or that counters “fully explain” an effect from an inconclusive full-versus-counter contrast; no equivalence margin is specified here.

## Analysis units, uncertainty and multiplicity

The independent source-history count remains **three**, with maximum three. No trained descendant, additional arm, question or paired model contributes another history. Parent and extension results overlap; they are not two independent replications. Do not pool the 0.5B and 1.5B histories into a six-history estimate.

Build each contrast from the complete jointly paired raw outcome vector, average histories before question resampling, and preserve all six arms and all scheduled checks within each sampled question. Use 19,999 PCG64 paired-question bootstrap resamples with seed **2026120411 for addition** and **2026120412 for subtraction**, and linear 2.5%/97.5% quantiles. Use the same draws for all metrics within each task. Report the frozen 95% Hoeffding sensitivity intervals using per-question contribution range `[-1,1]` for simple effects and `[-2,2]` for interactions; normalized positive time weights preserve these bounds.

There are 512 question units per task, not 1,536 independent history-question units. These intervals concern question sampling conditional on the three fixed trained sources and schedules, using the independent-question approximation. They do not estimate population variation over training histories or future sampling seeds. Zero-width intervals or intervals crossing zero do not establish certainty or equivalence. No secondary result can replace the primary, and no familywise significance claim is made for the full secondary table. Do not inspect ordinary confidence intervals repeatedly to decide when to stop or add histories.

The conditional analysis should contain 30 contrast rows, 90 per-history contrast rows and 108 accuracy cells covering 55,296 evaluation records from the six selected arms. The parent rewind records remain available separately. For every history and arm, report scheduled rounds, actual optimizer updates, reward-informative groups and nonzero-advantage responses, including zero-update rounds. Also report generated tokens, evaluation time, training time and storage/backup overhead; the fixed rollout budget is not equal actual compute.

## Freezing and independent verification

The design freeze must bind this protocol, all arm definitions, exact primary/guard/secondary selectors, analysis code and random seeds, source registry, parent design identity, parent question/schedule/source identifiers, numerical requirements, qualification rule and maximum work before the timing boundary above. If source/final comparator hashes are not yet available, a later identity-only manifest may append them after all parent sources are retained. It cannot revise the scientific design based on outcomes. Record the parent raw-audit and analysis identities when available.

A new independent auditor is required. The parent rule that a reset arm has empty optimizer state is incompatible with counter-only reset. Verify the added arms' rewards, raw scoring, prompt/RNG schedules, unique coverage, step progression, round-zero/first-batch identity and input hashes. Independently compare trusted saved source and initial counter-arm tensors: unchanged policy and moments, only the declared step fields zeroed, and unchanged optimizer groups. The fresh scheduler, future data cursor and execution RNG setup must match the corresponding parent keep arm's composed repair-start state; they need not equal the historical source's scheduler, cursor or RNG. Preserve component-wise tensor hashes and the state inventories. A text-only scoring audit does not prove optimizer composition.

Completion requires all six added trajectories, 180 round records, 11,520 sampled training responses and 18,432 scientific evaluations; passed source, parent and extension audits; exact coverage of the combined comparison; unchanged input hashes; fixed analysis; and a verified persistent archive containing both new raw evidence and references to immutable parent evidence. Keep failed qualifications and interrupted attempts. A connected GPU, a draft, passed tests or partial arm completion is not a mechanism result.

## What would still require a new study

This minimal extension supplies a targeted component intervention on the same three 1.5B histories. It does not add independent training-history evidence. A population-level confirmatory claim requires a separate prospectively chosen new-history cohort, a scientifically justified effect/precision target, a sample-size plan with conservative variance assumptions and a fixed resource ceiling. No adequately powered sample size is asserted from the present three histories. Source/history selection, fault severity and stopping must not depend on favorable effects.

For each entirely new six-arm history, the same five-round prefix, paired 60-round sources and six 30-round repairs would cost 305 scheduled rounds and 19,520 sampled training responses, plus 18,432 scientific evaluations under this schedule. These arithmetic counts do not justify a particular cohort size. More models, larger hardware or more question rows alone do not establish a mechanism or conference readiness.
