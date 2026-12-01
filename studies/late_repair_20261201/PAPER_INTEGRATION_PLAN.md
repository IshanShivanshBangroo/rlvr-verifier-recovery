# Paper integration draft for the late-correction follow-up

Prepared 1 December 2026. This is a separate writing draft. It does not replace the completed 27-page manuscript or amend either experiment. All new scientific outcomes remain pending. A launch receipt is evidence of launch, not completion or a successful analysis.

The follow-up protocol and analysis were committed at `140fe209a2fe4c01e720cf929d9f1719bc8dbd39` on `review/late-repair-20261201` before new held-out responses. Preparation is bound by freeze SHA-256 `a0eb806f8d3cc9dd4a098d8a7eeadea0b0f022f59d517cb7a08d94b63b3c0f79`. The observed launch was 1 December 2026 at 15:24:57 UTC, or 10:24:57 a.m. Eastern. Sources are `FREEZE_COMMIT_RECEIPT.json`, `LAUNCH_RECEIPT.json` and `repo/studies/late_repair_20261201/PRELAUNCH_REFERENCE.json` beside this draft.

## Central argument and scope

The paper should center on a practical question about training history. After an erroneous numerical verifier has operated for a known period, does correcting it and continuing differ from restoring the complete last-clean state? The original round-35 comparison remains an essential result. Its discovery deficit did not satisfy the frozen criterion, and its final rollback-minus-continuation interval did not resolve an advantage. The continued-fault branch subsequently developed a larger deficit. That later observation motivated a separately frozen follow-up at round 65.

The follow-up can test the strategy comparison after longer fault exposure. Its fresh evaluation can establish whether the selected late checkpoints still show a substantial clean-control gap on new questions. It cannot establish a general law for choosing correction time, a population effect across training seeds, or generality across model families. Those distinctions should appear in the abstract and discussion, not just an appendix.

Use the original result and follow-up as two sequential studies with separate primary endpoints. Do not combine their p values, pool their questions into one interval, or count them as six independent training seeds. The sixteen-implementation inference study addresses a separate measurement question. Retain it as a compact secondary section, with full provider and parser diagnostics in the supplement if paper length requires reduction. It does not validate training recovery across sixteen models.

## Proposed paper order

| Section | Main purpose | Material to retain or add |
| --- | --- | --- |
| Abstract | State the training decision, original finding and follow-up result once verified | Keep the original unresolved endpoint and failed discovery gate. Add only audited late-study values. |
| Introduction | Explain why correcting the reward does not itself specify what training state to keep | One precise strategy question, independent exact evaluation and the distinction between a clean-control gap and loss from prior competence. |
| Related work | Define the narrow comparison relative to existing fault, correction and rollback work | Retain the corrected novelty boundaries. Add any newly verified directly relevant rollback paper with its actual intervention and objective. |
| Common methods | Make the numerical fault and learning procedure reproducible | Pinned model, adapters, exact scorer, group-relative update, training splits and state restoration. |
| Original study | Present the initial controlled comparison and its limits | Development results briefly, all three fresh seeds, round-35 eligibility, original endpoint and exploratory late deterioration. |
| Late-correction follow-up | Explain why a new experiment was needed and how it was frozen | Exact source states, fresh questions, new schedule, primary endpoint, secondary trajectory summaries, costs and eligibility. |
| Training results | Answer the strategy question in the declared order | Fresh baseline, primary late endpoint, all seed effects, operational recovery if eligible, trajectory summary and costs. |
| Separate inference audit | Explain what a false-credit count can conceal | Sixteen implementations, eighteen strict false awards, format and output-cap context, separately labeled diagnostics. |
| Discussion and limits | State what changed in understanding and what remains unanswered | Early versus late selection history, conditional inference, coupled rollback state and limits of fixed budgets. |
| Reproducibility and contribution statement | Make evidence and roles inspectable | Both immutable study identities, source and analysis hashes, archive access and accurate documented individual roles. |

The previous 27-page manuscript, its PDF identity and all original results should remain preserved as a dated version. A revised paper should receive a new date/version and a receipt identifying the evidence added. The current draft contains no replacement abstract or conclusion because both depend on the pending results.

## Research questions for the integrated paper

1. What does independent exact evaluation show at the original intervention point, and does that condition support a recovery interpretation?
2. In the separately frozen follow-up selected after later deterioration, how does complete-state rollback compare with corrected continuation after thirty additional rollout rounds?
3. How do output format, completion limits and numerical acceptance rules affect apparent false-credit exposure in the separate inference sample?

Question 2 is the follow-up's primary scientific question. Secondary trajectory, recovery and subtraction results should support interpretation without replacing an unresolved primary comparison. The paper should state that the follow-up was motivated by observed original results, rather than describing the whole sequence as one prospectively fixed experiment.

## Method prose for later integration

### Selection and frozen scope

The original study corrected the verifier at external round 35. Its clean-minus-faulty addition deficits were below the required five-percentage-point threshold in all three research seeds, so recovery time was not assessed. Continuing the fault to round 65 produced larger observed deficits. We therefore specified a separate follow-up comparing permanent verifier correction with complete last-clean-state restoration after that longer exposure. The intervention time and the three existing seed histories were selected after observing the original results. The follow-up protocol, code, source checkpoints and new question set were bound by hash and committed before any response to the new held-out questions. This is a conditional follow-up of selected training histories, not an independent training-seed replication or external preregistration. The original endpoint and eligibility result remain unchanged.

### Checkpoints and intervention branches

The follow-up uses seeds 1173, 1271 and 1379 from completed run `20261130T053915Z-research-4cdace5f`. Clean training starts from the original clean round-65 checkpoint. The never-corrected and corrected-continuation branches both start from the original never-corrected round-65 checkpoint. They differ in whether the original systematic numerical fault remains active or is permanently replaced by exact verification. Rollback restores the complete round-5 last-clean state and uses exact verification. Restoration includes adaptation weights, optimizer, scheduler, random state, training-data cursor and optimizer-step count. Evaluation preserves the training random state.

Each branch has a fixed budget of thirty additional rollout rounds. A round samples eight prompts and eight responses per prompt, with the original 32-token generation cap, generation batch size four and update microbatch size one. Model revision, FP32 execution, rank-eight adaptation, training examples, prompt, optimizer and learning rate are inherited from the original experiment. An uninformative reward group can yield no optimizer update, so rollout rounds and actual updates are reported separately.

At follow-up round 30, clean training retains 95 clean rounds. Corrected continuation retains 95 rounds, including sixty faulty rounds. The never-corrected branch retains the fault through external round 95. Rollback retains 35 clean rounds after restoring round 5. This comparison evaluates complete recovery strategies at equal additional rollout rounds. It does not match retained training depth, generated tokens, optimizer updates or elapsed time, and it does not isolate one restored state component. The earlier faulty computation remains incurred work.

### New evaluation questions

The follow-up fixes 2,048 addition and 2,048 subtraction questions generated from integer-cent operands between 1.00 and 99.99 using split seed 951203. Preparation excludes 6,703 recorded unordered operand pairs from available prior training, development, screening, calibration and evaluation records, including both earlier inference designs and fixed prompt demonstrations. Pairwise combinations from explicitly recorded multioperand sums are conservatively excluded. Natural-language problems cannot be mapped exhaustively to these two-operand identities, which limits the exclusion claim. The new question-file SHA-256 is `6315d8c8cf997a3086b39c2d8a8e34096766588a100b313250e06bba0fd7107a`.

Every branch and seed uses the same new questions. Addition is evaluated at follow-up rounds 0, 10, 20 and 30, and subtraction at rounds 0 and 30. Each scheduled question receives one fresh greedy response. Strict exact correctness is the primary metric. Numeric correctness, format compliance and truncation are retained as diagnostics, and no competence screen filters this test set. Evaluation batch size 64 was selected before new held-out responses after compatibility checks against batch size 16 on previously recorded development and screening questions. These checks establish agreement on the preflight questions, not universal batch invariance.

The continuation and never-corrected round-zero evaluations represent the same faulty checkpoint and must agree. Rollback round zero is measured immediately after restoration. It therefore represents the last-clean state rather than the shared faulty pre-intervention state. At baseline, both clean-minus-faulty and pre-fault-minus-faulty differences are reported separately for every seed. The second comparison uses fresh responses from the restored state. A gap from a cleaner trajectory is not, by itself, evidence of loss from the model's own earlier performance.

### Primary analysis and uncertainty

The primary estimand is rollback minus corrected-continuation strict addition accuracy at follow-up round 30, weighting the three fixed seeds equally. Each question contributes the mean of its three paired seed differences. The point estimate averages these 2,048 question contributions. The 95% percentile bootstrap uses 19,999 resamples with NumPy PCG64 seed 2026120101 and linear quantiles. It resamples question identities jointly, retaining the complete branch, time and seed outcome vector for each sampled question. The sampling units are 2,048 questions, not 6,144 independent seed-question observations. The interval estimates question uncertainty conditional on the selected trained policies and an independent-question approximation. It does not quantify variability over future training seeds.

A separate Hoeffding sensitivity interval uses the bounded per-question seed average in [-1, 1], with an unclipped 95% half-width of approximately 6.002 percentage points. Both intervals retain their respective assumptions and limits. Three seed-specific exact McNemar tests form a secondary Holm family, separate from the original study's family. An interval crossing zero or a test that fails to reject does not establish equivalence.

### Secondary trajectory, recovery and cost measures

For addition, the time-averaged deficit below the simultaneous clean branch is the normalized trapezoid summary over rounds 0, 10, 20 and 30, with weights 1/6, 1/3, 1/3 and 1/6. Negative deficits are retained. The paired rollback-deficit-minus-continuation-deficit contrast includes rollback's immediate restoration effect at round zero. The final never-corrected-minus-clean addition contrast and the final rollback-minus-continuation subtraction contrast are secondary. Subtraction uses its own question identities and bootstrap seed 2026120102. These analyses provide pointwise conditional intervals and do not support a familywise significance claim across outcomes.

Operational recovery is assessed only if the fresh round-zero clean-minus-faulty addition gap exceeds five percentage points in every seed. If any seed fails, recovery time remains unassessed for both strategies in every seed, while all trajectories and endpoints remain in the analysis. If the gate passes, the operational criterion requires a deficit no greater than five points at three consecutive scheduled checks. The first observed qualifying check and its confirmation check are reported separately. An immediate restored-state crossing can begin at round zero and be confirmed at round 20. A first observed qualifying check at round 10 is bounded by the preceding observation and confirmed at round 30. These discrete observations do not identify the unobserved path or prove permanent recovery. Failure to complete a qualifying triple within the fixed budget is right-censored at round 30.

Costs include generated training tokens, actual optimizer updates, generation time, update time and evaluation time. Evaluation duration is counted once per call, including calls containing both tasks. Round elapsed time and its generation/update components are alternative summaries and are not summed together. Available restore, load, export and audit costs are stated separately. Incremental follow-up totals remain distinct from the computation already incurred during the original training history. The results should not be described as an equal-cost comparison or a cost optimum.

### Completion and evidence integrity

The planned complete record contains twelve branch trajectories, 360 new rollout rounds, 23,040 training responses and 147,456 evaluation responses. These are expected coverage counts, not completed observations at the time of this draft. The analysis requires the completed branch inventory, exact frozen question contents, unique response identities, scoring invariants and agreement between the shared faulty baselines. It checks the frozen configuration, protocol, source bundle and active analysis/audit hashes before interpreting results. Saved outputs receive independent exact rescoring. Analysis records before-and-after input hashes. Technical interruption may resume the exact committed state while preserving uncommitted tails as interruption evidence. Resource-limited incompletion must be reported without substituting values for missing outcomes.

## Planned tables and figures

| Item | Content | Verified source required |
| --- | --- | --- |
| Table A | Original and follow-up design, intervention times, question sets, source histories, branch counts and separate endpoint identities | Original protocol and follow-up freeze/config. |
| Table B | Fresh baseline strict counts and per-seed clean-minus-faulty and pre-fault-minus-faulty differences with intervals | `counts.csv`, `baseline_contrasts.csv` and analysis receipt. |
| Table C | Late primary estimate, question-bootstrap interval, Hoeffding sensitivity interval and every seed's paired counts/tests | `addition_contrasts.csv`, `per_seed_tests.csv`. |
| Table D | Gate result, recovery status, first observed qualifying check, confirmation check and censoring for each repair branch/seed | `recovery.csv`; no inferred times from the plot. |
| Table E | Incremental rounds, updates, tokens and measured times by seed and branch | `incremental_costs.csv` and raw resource records. |
| Figure A | Three panels of fresh-holdout addition accuracy, one per seed, showing all four branches at their recorded checks | `counts.csv`; mark rollback round zero as post-restoration. |
| Figure B | Primary late endpoint with both uncertainty summaries and seed effects; original endpoint shown separately if useful | Separate original and follow-up tables, explicitly labeled as different question sets and stages. |
| Figure C | Time-averaged deficit contrasts and endpoint subtraction as secondary findings | `addition_contrasts.csv` and `subtraction_contrasts.csv`; never replace Figure B. |

Do not draw a continuous accuracy curve connecting the old question set to the new question set. If the two study stages share a figure, use separate panels with their question sets named. Do not place a precise recovery onset between observed checks without showing the interval and the operational definition. All numeric values must be copied from audited outputs; blank result cells stay unfilled until those outputs exist.

## Result-dependent interpretation

| Observed outcome after completion | Defensible interpretation |
| --- | --- |
| Fresh discovery gate fails | The selected late states did not meet the declared fresh-evaluation condition. Report the complete endpoint; leave recovery time unassessed. |
| Primary interval includes zero | The specified endpoint comparison does not resolve a direction under its conditional uncertainty analysis. Do not claim equivalence. |
| Primary interval favors one strategy | Report the direction and magnitude for this fixed model, selected histories, question generator and round budget. It does not establish a universal recommendation. |
| Endpoint remains unresolved but trajectory deficit differs | Report a secondary difference in the measured path over the fixed schedule. Keep the unresolved primary conclusion explicit. |
| A strategy satisfies the three-check criterion | Report operational recovery with the observed onset/confirmation bounds. Do not infer permanent restoration or equal-compute efficiency. |
| The gate passes but no qualifying triple appears | Report right censoring within the thirty-round budget, not irreversible failure. |
| The run or independent audit is incomplete | Report status and available descriptive records. Do not publish a complete-study endpoint or interpret a partial favorable contrast as final. |

## Course criteria and evidence

This mapping uses the instructor's original logistics slides in `course_sources/IST597_002/1-logistics.pdf`. It does not assert that a private feedback message was recovered or that a particular grade follows.

| Direct course criterion | Source | What the integrated paper supplies |
| --- | --- | --- |
| Reliability analysis or meaningful extension is permitted under Track A | Page 15 | A controlled numerical-verifier study with separate original and late intervention comparisons. |
| Research should advance understanding of existing methods | Page 17 | An evidence-based answer about the consequences of retaining versus restoring training state, including unresolved or negative findings. |
| Explain novelty, existing weaknesses and how the idea adds to existing methods | Page 19 | A narrow comparison against directly relevant fault/correction/rollback literature, with no first-study claim. |
| Use task metrics, baselines, stress tests and cautious interpretation | Page 6 | Exact accuracy, clean and never-fixed controls, baseline-change distinctions, conditional uncertainty, resource accounting and separate measurement diagnostics. |
| Present the completed findings and submit a conference-paper or technical-report form | Page 13 | A revised integrated manuscript and presentation once late-run completion and audits are verified. |
| Communicate through reproducible code and reports | Page 6 | Frozen commits, immutable source states, saved responses, independent rescoring, exact table sources and reproduction records. |
| Document individual contributions and be able to explain submitted work | Pages 13 and 10 | An accurate contribution statement based on actual roles, plus clear explanations of state restoration, reward updates, uncertainty units and failed gates. |

The submitted midterm made persistence and continuation versus rollback primary, spread secondary, and deferred the repair-time sweep and prefix probe. The follow-up strengthens that primary comparison. It does not complete a systematic timing sweep, a second error-pattern experiment, a validated recovery predictor, a full-parameter comparison or a trained second-model replication. Those aims remain outside the completed evidence unless separately undertaken and reported.

## Integration checks after results arrive

1. Verify complete coverage and all independent audit statuses before replacing any pending status.
2. Keep the original round-35 endpoint, its failed gate and late-fault exploratory result visible with their original labels.
3. Populate the new primary table first, then the prespecified secondary tables without selecting on favorability.
4. Write the revised abstract and conclusion only after all seed effects, gate outcomes and costs have been checked.
5. Preserve both protocol identities, the selection history and all scientific limitations in the revised version.
6. Confirm the current related-work references against their primary sources before final citation changes. Do not infer novelty from the number of experiments or implementations.
7. Render and inspect the revised paper and update presentation, poster or narration only from the same verified tables.

No new result is asserted in this draft. It is ready for evidence-based integration after the follow-up completes.
