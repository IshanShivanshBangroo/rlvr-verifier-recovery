# Continuation record, 1 December 2026

This record brings together the completed study, the recovered course requirements, and the work left when the earlier conversation ended. It is based on repository files, saved reporting materials, retrieved conversation excerpts, and the checks described below. It does not claim that every message of the earlier conversation was recovered verbatim.

The research finding is now concrete. In three selected training histories, complete-state rollback met the operational recovery rule earlier and had a smaller time-averaged accuracy deficit. Corrected continuation achieved higher addition accuracy after 30 additional rounds. The original study remains a separate completed result with an inconclusive endpoint comparison and an unmet recovery-time eligibility condition.

No new model calls or training were performed for this recovery and reporting work. The completed protocols, questions, seeds, exclusions and frozen analyses remain unchanged.

## Repository and continuation point

The review branch inspected for this recovery is `review/late-repair-20261201`, at commit `71a0f0a` before this continuation update. The recorded main head is `37a9693`; main remains unchanged. The overview and late-study execution record already include the completed follow-up. The interrupted task was locating the original runtime `preflight.json`, checking its exact bytes against the published identity, and adding the missing detailed record to the same review package.

The original runtime preflight has now been recovered and matched to its recorded size and SHA-256. The exact record is included in the review update alongside the new recovery receipt. It is distinct from both the aggregate publication summary and the preparation preflight bound by `FREEZE.json`. A newly written summary must never be described as the original runtime receipt.

Start with these records when continuing work.

- [Completed original study](FINAL_RESULTS_20261201.md)
- [Completed late-study execution record](ACTIVE_LATE_REPAIR_20261201.md)
- [Late-study tables, figures and notebook](../studies/late_repair_20261201/completed/README.md)
- [Publication assessment and separate extension plan](../studies/late_repair_20261201/completed/reproduction/PUBLICATION_ASSESSMENT.md)
- [Final numerical and research-gap review](FINAL_RIGOR_REVIEW_20261201.md)
- [Late delivery record](../studies/late_repair_20261201/completed_delivery/DELIVERY_STATUS.md)
- [Raw-evidence archive guide](EVIDENCE_ARCHIVES.md)

## What Jinghui Chen requires

The recovered lecturer file `1-logistics.pdf`, especially slides 6–9, 13, 15 and 17–19, distinguishes the research-oriented project from an application build. Its research direction is to advance understanding of existing generative-model methods, with a research report and a possible later conference or journal paper. A publication is an ambition, not evidence that acceptance is a condition for finishing this course project.

| Requirement or course component | Recovered instruction | Consequence for this project |
| --- | --- | --- |
| Course weights | Final project 50%, tutorials 30%, teamwork 10%, attendance 10% | These are course-level weights, not a detailed final-project scoring rubric. |
| A threshold | At least 93 | The project materials alone cannot establish the final course grade. |
| Research contribution | Explain novelty, the weakness addressed and how the work advances understanding | Lead with the difference between operational recovery and fixed-endpoint accuracy. Do not claim a new algorithm or the first discovery that faulty rewards can harm performance. |
| Evaluation | Relevant baselines and meaningful metrics | Explain clean, never-corrected, corrected-continuation, full-state rollback and the original random-control branch. Distinguish endpoint accuracy, sustained operational recovery, time-averaged deficit and measured work. |
| Research reporting | Related work, concrete evidence, reproducibility and contributions | Preserve the earlier null result and failed gate, state the follow-up selection, give exact tables and analysis sources, and describe individual contributions accurately. |
| Presentation and poster | Jinghui Chen’s Canvas announcement “After Holiday Plan”, posted 20 November at 16:11, requires a 5–8 minute video and a one-page poster by 1 December, with presentations on 4 December 2026 | Two saved screenshots of the original announcement have now been visually inspected. The course-wide convention on slide 8 is 11:59 p.m. Eastern on the due date. Submission is not verified. |
| Final report | The same announcement requires a final project report by 11 December | No report page limit or point-by-point rubric appears in the announcement. |

The recovered original notice is [After Holiday Plan on Canvas](https://psu.instructure.com/courses/2484548/discussion_topics/17743749). Source screenshots are `image.webp` and `image(1).webp` in the saved IST597_002 project files. Their persistent file identifiers are `libfile_fde3_f-9e80f0172b648191946a15e047fefc5b_c8a934a95270819192e7e78c42524c08` and `libfile_fde3_f-fac576fed800819181e41b2af8660662_c8a934a95270819192e7e78c42524c08`. This direct source supersedes the earlier recovery gap about the presentation announcement.

A detailed final-project grading rubric has not been found. The course mapping above supports a careful completeness review, not a promised score. The lecturer's research interests and publications can inform the discussion of related work, but they are not a substitute for course instructions or evidence of private grading preferences.

## Recovered initial research-gap requirement

A targeted retrieval of the initial Develop AmenBench discussion recovered the user’s 13 September 2026 report of Jinghui Chen’s guidance. The report called for a connected body of existing research, an existing research gap, an explanation of the contribution and intended beneficiaries, relevant existing approaches, and an explanation of the proposed improvement. It also reported that human participants were not required for research-oriented work. The user then emphasized that the study should resolve a real gap and a clear problem, rather than provide a precise comparison alone. On 14 September the user repeated the presentation instruction to explain novelty and compare with existing literature.

This provenance is a recovered user report of the instructor’s feedback, not a newly obtained direct message from the instructor or a complete verbatim transcript. The original logistics slides independently support the substance. Slide 19 asks what is novel, what weaknesses or problems current methods have, and how the idea may advance them. This requirement must remain explicit in future grading and research-strength reviews.

For the completed study, the defensible gap is missing comparative evidence about recovery after a known systematic verifier fault is corrected. In the inspected related work, the specific operational choice between retaining the affected training state and restoring the complete last-clean state was not directly settled using both recovery-trajectory and final-endpoint measures under a fixed additional-round budget. This is a bounded literature claim, not proof that no prior study exists.

The intended beneficiaries are researchers and training engineers deciding what state to resume after discovering faulty reward feedback. The completed late result shows why the criterion matters: rollback produced earlier operational recovery and less time-averaged deficit, while corrected continuation produced higher final accuracy in the three selected histories. That supplies evidence about a concrete checkpoint decision. It does not establish a general decision rule, total-cost advantage, or the mechanism responsible for the difference.

A research-gap claim therefore needs five linked parts in the final account: established prior evidence, the unresolved question, why answering it matters, the comparison that answers it, and the actual result with its scope. Reproducibility and successful audits strengthen confidence in that answer, but do not by themselves establish novelty. The earlier proposed semantic-method-rejection study, including choice-versus-execution tests and targeted method repair, must not be presented as completed by the numerical false-positive experiment.

## Evidence ledger

Each row is a different evidence set. Repeated evaluations of the same questions are response records, not independent questions. Branch counts are not independent training-seed counts. Audit and endpoint totals overlap where noted and must not be added indiscriminately.

| Phase | Completed evidence | Result and limit | Main record |
| --- | --- | --- | --- |
| Historical midterm inference | 1,024 saved responses and 14 independent audit checks | Inference and reward-placement evidence only. No policy updates. | [Historical results](RESULTS.md), `results/midterm_20261023/` |
| CPU development comparison | Two seeds, five branches, 196 executed rollout rounds, 108 optimizer updates, 1,568 training and 2,944 evaluation responses | Exact complete-state replay passed for both seeds. The study did not establish the target deficit or a recovery advantage. Independent scoring covered these 4,512 records plus 1,376 other development records, 5,888 in total, without discrepancies. | [CPU results](RESULTS.md) |
| T4 development qualification | Seeds 173 and 271, 190 rollout rounds, 117 updates, 24,008 saved responses | Clean-minus-systematic addition gaps were 9.765625 and 9.375 points. Declines from each seed's own pre-fault state were 6.25 and 5.078125 points. Both seeds passed the declared development gates. There were no recovery rounds. | [T4 qualification](QUALIFICATION_RESULTS_T4.md) |
| Original frozen T4 recovery study | Three new seeds, five conditions, 15 completed branches, 30 task endpoints, 2,048 questions per endpoint | Rollback minus continuation was +0.146484375 points. The conditional interval included zero. No seed met the discovery gate, so all six recovery-time entries remain `not_assessed`. | [Original final results](FINAL_RESULTS_20261201.md) |
| Sixteen-implementation inference comparison | 80 shared questions per implementation, 1,280 main outputs, no training | Strict scoring found 18 false awards across four implementations. This is not sixteen training replications or sixteen independent model families. Parser sensitivity and a separate 160-output setting diagnostic remain labeled separately. | [Inference study](../studies/verifier_susceptibility_20261130/README.md) |
| Post-hoc numerical-rule sensitivity | The same 1,280 saved outputs checked under 15 direction/width settings | The original 10% underestimate count remains 18. The same four implementations have events at 1%. This adds no trained models or new model calls. | [Sensitivity findings](../studies/posthoc_fault_sensitivity_20261201/FINDINGS.md) |
| Late-correction follow-up | The same three original histories, four conditions, 12 trajectories, 360 added rollout rounds, 147,456 evaluation and 23,040 training responses | All three histories passed the fresh-question deficit gate. Rollback recovered earlier under the operational rule; continuation had the higher final addition accuracy. | [Completed follow-up](../studies/late_repair_20261201/completed/README.md) |

The original frozen study's saved independent audit covers 440,805 records, comprising 390,693 evaluation, 47,040 training and 3,072 screening responses. Its 61,440 endpoint responses are included in the evaluation total. All 24 trajectory checks and all three full-state replays passed. Seed 1173 nevertheless failed the informative random-control diagnostic, with seven choice batches against eight required. Correct replay does not make that diagnostic pass.

The inference comparison's strict false awards were 13/80 for local Qwen2.5-0.5B, 3/80 for Mistral Small 3.1, and 1/80 each for Qwen2.5 Coder 32B and Llama 4 Scout. Twelve implementations had no recorded false awards under that rule. The marker-only parser sensitivity produced 54 events on the same outputs; it does not replace the strict main metric. The inference resource amendment from 128 to 80 questions and its rationale remain part of the study record.

## Preserve the original primary result

| Quantity | Original frozen study |
| --- | --- |
| Rollback addition endpoint | 5,619/6,144, or 91.455078125% |
| Corrected-continuation addition endpoint | 5,610/6,144, or 91.30859375% |
| Rollback minus continuation | +0.146484375 percentage points |
| Conditional paired-question bootstrap 95% interval | [−0.4557291667, +0.7486979167] points |
| Hoeffding 95% sensitivity interval | [−5.8555330707, +6.1485018207] points |
| Clean-minus-faulty discovery gaps | 2.197265625, 1.171875 and 1.708984375 points |
| Recovery-time status | `not_assessed` for all six repair entries |

The original primary sampling units are 2,048 shared question identities, each retaining its complete three-seed outcome vector. The 19,999-draw bootstrap uses the frozen seed 87103265. The result establishes neither superiority nor equivalence. An unassessed recovery time means neither immediate recovery nor a censored recovery failure.

## Exact late-study results

The late study used 2,048 fresh addition questions and 2,048 fresh subtraction questions, excluding 6,703 previously recorded operand pairs. It compared clean, never-corrected, correction-and-continue, and complete-state rollback for 30 additional rounds per branch. The follow-up was chosen after inspecting the original results and then frozen before its fresh responses. It is a conditional evaluation of selected histories, not new-seed replication.

| Endpoint or trajectory quantity | Completed value |
| --- | --- |
| Final addition accuracy, continuation | 92.529296875% |
| Final addition accuracy, rollback | 90.9016927083% |
| Final addition accuracy, clean | 92.4967447917% |
| Final addition accuracy, never corrected | 73.779296875% |
| Primary rollback-minus-continuation endpoint | −1.6276041667 percentage points |
| Primary conditional bootstrap 95% interval | [−2.24609375, −1.025390625] points |
| Primary Hoeffding 95% sensitivity interval | [−7.6296216124, +4.3744132791] points |
| Continuation time-averaged deficit below clean | 3.8872612847 points |
| Rollback time-averaged deficit below clean | 1.1366102431 points |
| Difference in time-averaged deficit, rollback minus continuation | −2.7506510417 points |
| Conditional interval for that deficit difference | [−3.80859375, −1.7144097222] points |
| Hoeffding interval for that deficit difference | [−8.7526684874, +3.2513664041] points |
| Secondary subtraction endpoint, rollback minus continuation | −0.6673177083 points |
| Conditional interval for subtraction | [−1.0904947917, −0.244140625] points |
| Hoeffding interval for subtraction | [−6.6693351541, +5.3346997374] points |
| Never-corrected minus clean final addition endpoint | −18.7174479167 points |

The late primary bootstrap retains the three-history vector for each shared question, uses 19,999 draws and seed 2026120101, and describes question-sampling uncertainty conditional on these histories. Its interval excludes zero, while the prespecified Hoeffding sensitivity interval crosses zero. Both belong beside the result. The time-averaged deficit is a secondary metric, using normalized trapezoid weights and retaining negative gaps; the immediate post-restoration value contributes to it.

| History | Fresh clean-minus-faulty gap | Own pre-fault-minus-faulty gap | Rollback recovery | Continuation recovery |
| --- | --- | --- | --- | --- |
| 1173 | 11.669921875 points | 10.302734375 points | First qualifies at round 0; confirmed at 20 | Right-censored at 30 |
| 1271 | 11.1328125 points | 10.009765625 points | First qualifies at round 0; confirmed at 20 | Right-censored at 30 |
| 1379 | 8.10546875 points | 7.03125 points | First qualifies at round 0; confirmed at 20 | First qualifies at 10; confirmed at 30 |

The operational rule requires performance no more than five points below the paired clean branch at three consecutive scheduled checks. All repair branches were within five points of clean at the final check. Two continuation histories lacked the required three-check sequence within the budget; this is not evidence of permanent failure. Round 0 is post-restoration for rollback and does not mean zero elapsed recovery time.

Measured incremental training work was 48,986 generated tokens and 70 updates for continuation, versus 49,261 tokens and 69 updates for rollback, across the three histories. Recorded round time totaled about 884.391 and 924.743 seconds respectively. These are not total end-to-end costs. Restoring a checkpoint does not erase the faulty training already incurred.

The exact sources are [addition contrasts](../studies/late_repair_20261201/completed/analysis/addition_contrasts.csv), [subtraction contrasts](../studies/late_repair_20261201/completed/analysis/subtraction_contrasts.csv), [counts](../studies/late_repair_20261201/completed/analysis/counts.csv), [baseline contrasts](../studies/late_repair_20261201/completed/analysis/baseline_contrasts.csv), [recovery records](../studies/late_repair_20261201/completed/analysis/recovery.csv), [per-history tests](../studies/late_repair_20261201/completed/analysis/per_seed_tests.csv), and [incremental costs](../studies/late_repair_20261201/completed/analysis/incremental_costs.csv).

## What was checked again in this continuation

These new checks are separate from the historical Colab execution and audit receipts. Archive integrity, byte identity and successful analysis replay establish consistency of the preserved evidence; they do not independently attest the original model generation.

| New check | Verified result in this continuation |
| --- | --- |
| Original raw archive | 468,397,961 bytes; expected SHA-256 matched; all 300 ZIP members passed CRC verification |
| Late raw archive | 234,806,036 bytes; expected SHA-256 matched; all 94 ZIP members passed CRC verification |
| Missing runtime preflight | Original 249,074-byte record recovered; expected SHA-256 matched |
| Published late release | All 62 originally published package files matched the verified package by byte length and SHA-256. The old release manifest contained 60 entries; the supplemental manifest contains 61 after adding the original preflight. |
| Default results notebook | All 13 code cells rerun successfully |
| Frozen late analysis and audit | All seven CSV tables and both the analysis and independent-audit receipts reproduced byte for byte |
| Independent raw-response scoring | All 170,496 records checked again with zero disagreements, comprising 147,456 evaluation and 23,040 training responses |
| Frozen source verification | All 25 checked source files matched the freeze |

| Artifact | SHA-256 |
| --- | --- |
| Original raw archive | `482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807` |
| Late raw archive | `346dde1f2c50430cedf75f3d10c40466ffde021aa5d8002deb5c341f5606b393` |
| Recovered runtime preflight | `a3f347a16c3f58ba3323cac83049163403199d34258515856a5eae693c87483e` |
| Frozen late preparation | `a0eb806f8d3cc9dd4a098d8a7eeadea0b0f022f59d517cb7a08d94b63b3c0f79` |

The eight published figures comprise six core figures and two exploratory diagnostics. The core figures show aggregate addition trajectories, the fixed addition endpoint, individual histories, time-averaged deficits, operational recovery and measured costs. The diagnostics show accuracy against training tokens and reward acceptance against strict training correctness. The original release manifest remains preserved in [the historical manifest](history/late_repair_release_manifest_71a0f0a.json). The new checks are recorded in [the preflight recovery receipt](PREFLIGHT_RECOVERY_20261201.json), [fresh raw verification](continuation_checks_20261201/fresh_raw_verification.json), [fresh notebook execution](continuation_checks_20261201/notebook_execution_new.json), and [GitHub release verification](continuation_checks_20261201/github_release_verification.json).

## Scientific limits to retain everywhere

The training result concerns one pinned Qwen2.5-0.5B-Instruct model, one trained numerical fault pattern, synthetic decimal arithmetic and three selected source histories. Subtraction is a related evaluation task, not a second independently trained fault family. The sixteen inference implementations do not broaden the training replication.

Rollback restores adaptation weights, optimizer, scheduler, random state, data cursor and update step together. The current experiment cannot identify which component causes the observed tradeoff. Immediate threshold qualification partly follows from restoring a previously competent state. Equal rollout counts do not imply equal tokens, updates, elapsed time or retained training depth.

The original and late studies use different held-out identities and intervention settings. They must not be pooled as independent replications or used to infer a causal intervention-timing effect. Fresh questions strengthen conditional evaluation but do not create new training histories. Operational recovery is a sustained threshold rule, not equivalence or permanent recovery.

The completed result supports a bounded empirical report. Broader publication work would require a separate design for new histories, additional model and fault conditions, component comparisons and fuller cost accounting. These extensions were not executed and are not hidden requirements for completing the existing course scope.

## Remaining reporting and submission work

The late delivery already contains a nine-page paper, a one-page poster, twelve main presentation slides plus an appendix, and a 932-word narration script. Their existence does not establish submission. An [editable presentation](https://chatgpt.com/space/page_c9d574e903d88191a48d28f63e1e9e6e) is recorded in the delivery status. A native PPTX export and a final video that includes the late finding have not been verified. The older 437-second video fits within 5–8 minutes but predates the late follow-up and must not be labeled as the current final account without checking its content.

The subsequent grading and publication review read all nine pages of the current saved paper and the current one-page poster. Both preserve the original inconclusive result, failed gate, reused-history scope and primary sensitivity interval; no numerical inconsistency was found. Remaining reporting improvements are to state in the abstract that the primary Hoeffding interval crosses zero, clarify the conditional uncertainty on the poster’s secondary deficit contrast, add an instructor-accessible artifact address, change “Early repair differs from final accuracy” to “Early recovery differs from final accuracy”, and give the late result more time in the narration. The source record contains no evidence that the instructor has graded or endorsed these final results.

The next work should therefore proceed in this order.

1. Check the latest paper, one-page poster, slides and narration against the two-study account and the exact late tables above. Preserve the original inconclusive result and failed gate, state the selected-history scope, and keep both endpoint intervals visible.
2. Inspect the recorded editable presentation and verify or create its native PPTX export if needed for delivery. Check slide completeness, legibility, references and figure labels, including the post-restoration meaning of round 0.
3. Produce and inspect a 5–8 minute video from the current narration and slides. Check duration, audio, slide timing and that the late follow-up is included. A prior video or a script alone is insufficient evidence of completion.
4. Check that the poster is one page and readable at its intended size. Give priority to the central trajectory-versus-endpoint finding and retain the scientific limits.
5. Verify access to instructor-facing artifacts and the required submission destination. The original presentation announcement is now recovered; a detailed final rubric remains unavailable. Keep any unresolved submission or grading details explicit.

The evidence is sufficient to continue the completed project without rerunning training. The remaining priority is a consistent, accessible final presentation package, followed by explicit verification of what was actually submitted. Neither successful audits nor polished materials guarantee a particular grade or publication outcome.
