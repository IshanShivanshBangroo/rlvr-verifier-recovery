# Completion criteria and evidence

This is the historical checklist for the earlier CPU development comparison. Its status column and test count are retained for that stage. For the paid T4 study and current paper integration, use [the 30 November finalization checklist](FINALIZATION_ALIGNMENT_20261130.md) and [the active study record](ACTIVE_T4_STUDY.md).

This checklist follows the research goals in the submitted midterm and proposal, together with the original instructor slides recovered in the readiness assessment. Slides 17 and 19 require an advance in understanding, a justified contribution and an explanation of weaknesses in existing methods; a working implementation alone does not establish that contribution. The final-course rubric has not been supplied here, so this is not a claim of a guaranteed grade.

| Goal | Evidence required | Current position |
| --- | --- | --- |
| Reproduce the midterm pilot | Original responses, exact scoring, hashes and reconstructed summaries | Completed: 1,024 responses; 14 independent audit checks pass. |
| Implement the proposed solution | Working faulty and exact verifiers, controlled branches and saved states | Implemented and exercised on real models. The full branch integration audit passes 24 checks. |
| Establish usable initial competence | Correct answers, format compliance and separately measured numerical accuracy | Qwen matched calibration: 106/128 correct and 121/128 format compliant (94.53%), below the proposed 95% format gate. Its two counterfactual false rewards also fall below the eight-reward gate. The 135M model was not selected after zero observed strict accuracy in this calibration. |
| Demonstrate actual intervention | Real parameter changes and measured false-reward exposure | Main two-seed comparison completed 108 actual updates. Each shared faulty prefix assigned eight false rewards on 96 responses. Calibration false rewards are counterfactual; the earlier benchmark assigned none. |
| Measure persistence after verifier repair | Repeated held-out comparisons against a clean trajectory across independent seeds | Exploratory trajectories completed for both seeds. Neither showed a target deficit at discovery relative to clean, so persistence and recovery time are not established. |
| Compare continuation with rollback | Full-state restoration, paired endpoints, declared budgets and uncertainty | Both exact-state replay checks pass. All paired endpoints are available; all primary endpoint intervals include zero. The confirmatory comparison remains pending. |
| Measure spread | Held-out subtraction performance against the paired clean branch | Both seeds have complete held-out subtraction trajectories and paired intervals. No established spread finding. |
| Verify reproducibility | Pinned models, environment records, source snapshots, raw responses, checkpoints, tests and independent analysis | Main run passes all 24 record checks, independent scoring of all 4,512 raw records, six-file source verification and all ten endpoint checks. Current software suite: 179 passing tests. |
| Draw a supported conclusion | All attempted settings, null outcomes, limitations and evidence-linked claims | Completed development conclusion: actual exposure and verified state replay, without established target regression or recovery superiority. Results and uncertainty are reported in RESULTS.md. |

## Model coverage

| Model | New execution | Interpretation |
| --- | --- | --- |
| SmolLM2-135M-Instruct | Development inference and five-branch integration training | Useful implementation check; zero observed arithmetic baseline. |
| SmolLM2-360M-Instruct | Revision pinned; no new run yet | No performance claim. |
| Qwen2.5-0.5B-Instruct | Development inference, a verified informative update, a completed 50-round benchmark, and a complete two-seed/five-branch comparison | Actual exposure measured; recovery comparison remains unresolved. |
| Qwen2.5-1.5B-Instruct | Historical midterm inference; new revision pinned | New training not yet evaluated. |

The two families are publicly available, but running them still requires compute. Expanding model count is secondary to completing a valid controlled comparison with adequate exposure and uncertainty estimates.

## Infrastructure status

The connected GitHub account is `IshanShivanshBangroo`. The project repository has been created privately at https://github.com/IshanShivanshBangroo/rlvr-verifier-recovery. The user approved adding only this repository to the existing connector installation; the other selected repositories were retained. Public access is not enabled.

The shared historical Colab notebook was readable in the cloud browser. A signed-in GPU runtime was not available for new execution. New runs recorded in this package therefore identify their actual CPU hardware and are not described as T4 runs.

The [completed results](RESULTS.md) report all five branches and both seeds. The research template remains explicitly unrun. In 23 of 24 random-mode batches, error placement was forced, so a distinct systematic-versus-random conclusion is unsupported.

Both account connections were rechecked on 29 November 2026 (America/New_York). GitHub authentication and repository write access now work after browser creation and the approved repository-access update. Cloudflare account access and the model catalog work; remaining free usage could not be verified, and the available Workers AI interface does not execute this training-and-restoration study. No cloud training or inference job was launched during this connection check. See [the readiness assessment](RESEARCH_READINESS.md).

