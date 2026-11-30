# Independent methods and course review

Reviewed 30 November 2026. This review reads the two supplied PDFs, the current experimental implementation, frozen T4 protocol, existing audit documents, and report builder. It makes no model calls and changes no scientific input or frozen analysis. No applicable AGENTS.md was found inside this workspace.

## Assessment

The current project fits Track A as a reliability analysis and a meaningful extension of prior verifier-error research. It has progressed beyond the submitted inference-only pilot to an actual policy-training experiment with saved state, five comparison conditions, independent scoring, and an explicit statistical endpoint. This can produce a defensible research report even if rollback has no advantage.

The evidence presently inspected does not establish a completed research finding or readiness for a leading conference. The saved study is incomplete. Its first fresh seed also fails the prespecified discovery-loss requirement for reporting recovery time. The useful scientific question remains the fixed-budget endpoint comparison between correcting the verifier while continuing and restoring the entire last-clean state.

## What the attachments actually contain

- The four-page midterm report describes the earlier 1,024-response inference pilot and released-output analysis. It explicitly states that no policy update occurred in that pilot and that controlled training remained necessary.
- The 17-page proposal presentation includes older scope, two fault patterns, multiple repair times, prefix probes, a recovery predictor, and a two-point/two-check criterion. The later midterm supersedes these with narrower objectives and a five-point/three-check rule. A final presentation should use the executed design, with a brief explanation of the scope reduction.
- Neither PDF contains annotation objects. No additional professor comments or detailed final grading rubric were embedded in those attachments.
- Proposal slides 3, 6, and 11 contain broad claims that earlier work did not correct the verifier during training. The later literature audit and current report already narrow those claims. The old presentation should not be reused without correction.

## Critical interpretation limits verified against implementation

| Issue | Finding | Required reporting |
|---|---|---|
| Objective | `training.py` performs one freshly sampled group-relative update, no KL penalty, and a mean over response tokens followed by responses. It disables sampling filters and dropout. | State this exact optimization variant. Do not imply a full replication of multi-epoch, KL-regularized GRPO. The current report builder already does so. |
| Rollback intervention | The model, optimizer, scheduler, random states and data cursor are restored. Rollback at external round 65 is expected to reproduce clean round 35. | Interpret a whole recovery strategy. An effect cannot be assigned to resetting model weights alone. Replay identity is implementation evidence, not independent evidence that rollback improves performance. |
| Budget | Both recovery strategies receive 30 additional rollout rounds. Their generated tokens, actual optimizer updates, timing, and retained training histories can differ. | Describe a fixed-round comparison. Report actual resource use and the already incurred work discarded by rollback. |
| Random control | Random false rewards match the systematic counterfactual count on the random arm's own batch. Distinct policies later produce distinct error opportunities and total doses. | This compares dynamic reward rules, not placement at an identical total corruption dose. Give choice, forced-placement, and zero-error rounds by seed. |
| Capability loss | The seed-1173 clean-versus-faulty gap is 2.20 points, while its pre-fault-minus-faulty loss is only 0.88 points, with a reported exploratory interval spanning zero. | A gap against an improving control is not sufficient evidence that previous competence was lost. Keep both contrasts visible. |
| Recovery eligibility | `recovery_diagnostics` requires a discovery deficit above five points in every configured seed. Seed 1173 fails. | Recovery time is not assessed for this frozen run. Do not rename this instantaneous recovery, non-recovery, or right-censoring. Finish and report the fixed endpoint unchanged. |
| Recovery resolution | Only post-repair rounds 10, 20 and 30 are observed, and all three are needed for a crossing. | Even if eligible, this design offers one possible three-check window, onset bounded within rounds 0–10 and confirmation at round 30. It cannot resolve fine differences in recovery speed. |
| Statistical population | Common question IDs are resampled jointly for three fixed policy pairs. | The primary interval is conditional on these policies. The 6,144 seed-question observations are not 6,144 independent training experiments. |
| Competence screen | Selection uses at least seven successes from eight stochastic responses on separate questions. | Call it an operational screening rule. It does not certify an 80% or 90% true success probability for each item. |
| Scope | The model is one 0.5B family with rank-eight LoRA; tasks are short decimal addition and subtraction without requested reasoning traces. | Conclusions concern formatted arithmetic completion under this training rule. Do not claim broad reasoning, full-parameter-training, real production-verifier, or safety generality. |

## Improvements possible without changing the experiment

1. Complete the frozen run, then use the existing independent completion pipeline. Verify all seeds and branches, exact endpoint inventory, selected-cohort reconstruction, random assignments, response scores, three full-state replay comparisons, and computation totals. A completed archive alone is insufficient evidence that these checks passed.
2. Present all three seed effects alongside the pooled conditional endpoint and uncertainty. Keep qualification and fresh-study results in separate tables. Do not use qualification's larger deficit as the final research effect.
3. Show addition trajectories by seed, the primary endpoint interval, the discovery gap versus the pre-fault loss, fault exposure and random-choice opportunities, and measured cost. Use the saved outputs and clearly label exploratory diagnostics. No smooth fitted trend should imply unsampled training checkpoints.
4. Explain the difference between qualification and fresh-study outcomes without inventing a causal explanation. Development selection and fresh-seed variability are relevant limitations, not proof of why the change occurred.
5. Preserve the original failed and small development attempts. Report both zero-advantage groups caused by uniformly positive rewards and groups where a wrong answer actually received a positive relative advantage. False-positive counts alone do not measure how much incorrect behavior was reinforced.
6. Replace the old proposal's priority claims, impossible permanent-non-recovery wording, and deferred analyses in the final slides. The final paper should identify the implemented comparison, the evidence, and the unanswered questions.

## Course submission mapping

The directly supplied Track A description permits a new evaluation protocol, a reliability analysis, or meaningful extension of prior research. It does not require all of those categories simultaneously. Existing course-audit notes report a conference-style paper or technical report, presentation or demonstration, reproducible code, and individual contributions. The exact final point allocation and latest private feedback still require the actual instructor source before full rubric coverage can be certified.

A strong submission should make six things easy to inspect and explain: the question, the difference from prior work, the experimental controls, the numerical result and uncertainty, the reproducibility record, and the limitations. Counts of code tests and generated responses are supporting evidence; they cannot substitute for the research conclusion. A null or smaller-than-development result remains informative when the design and reporting are sound.

## Separate future study

For a conference-oriented extension, additional training seeds and an independently qualified second model would address generality more directly than another increase in test questions. A separately specified same-rollout or controlled-dose experiment could isolate reward placement. Component resets or altered replay order could test which part of rollback matters. These are new experiments with new protocols, not changes to this run after observing its results.

Choose an extension only after the completed current study identifies an unresolved question. Do not add methods solely to produce a larger favorable effect. Preserve this run and its outcome in every later report.

## Sources inspected locally

- `upload/IshanSB_CapabilityRegressionUnderSystematicVerifierErrorsInRLVR (2)(3).pdf`
- `upload/597_002_IshanShivanshB (1)(3).pdf`
- `working/rlvr-recovery-followup/src/rlvr_recovery/{training,experiment,evaluator,data}.py`
- `working/rlvr-recovery-followup/scripts/analyze_experiment.py`
- `working/rlvr-recovery-followup/docs/T4_RECOVERY_PROTOCOL.md`
- `working/rlvr-recovery-followup/configs/research_t4_qualified_2048_template.json`
- `finalization_audit/{methods_review,statistical_review,course_requirements}.md`
- `finalization_audit/build_completed_report.py`
- `deliverables/RLVR_Study_Report_2026-11-30.md`

This review independently checked the method and reporting details above. It did not rerun the GPU study or independently verify all external papers cited in the existing literature audit.
