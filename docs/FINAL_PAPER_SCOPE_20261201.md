# Final paper scope and evidence, 1 December 2026

The [full paper](../paper/RLVR_Verifier_Study.md) reports the completed frozen three-seed, five-branch training study alongside two earlier T4 development runs and a separate inference comparison of sixteen model implementations. The fresh training study has all fifteen seed-branch combinations and all thirty 2,048-question task endpoints. Its primary endpoint and completed audits are available in [the results record](FINAL_RESULTS_20261201.md) and [`results/completed_research_20261201/`](../results/completed_research_20261201/).

This note replaces the 30 November scope as the current account. The [dated 30 November note](FINAL_PAPER_SCOPE_20261130.md), original proposal, midterm submission, frozen protocol, partial observations and earlier assessments remain unchanged as history. The current report incorporates the completed endpoint; it does not change seeds, questions, thresholds, training source, exclusion rules or the frozen primary analysis.

## Completed questions and boundaries

| Question | Completed evidence | Interpretation limit |
| --- | --- | --- |
| How do rollback and corrected continuation compare at the frozen endpoint? | Three seeds, five branches, all thirty task endpoints. Strict addition accuracy differs by +0.146 points for rollback minus continuation, with conditional question-bootstrap 95% interval [-0.456, 0.749] and Hoeffding sensitivity interval [-5.856, 6.149]. | Neither superiority nor equivalence is established. Uncertainty is conditional on the three trained policy pairs, not a training-seed population estimate. |
| Was operational recovery time assessable? | Discovery gaps are 2.197, 1.172 and 1.709 points. None meets the required deficit above five points. All six continuation/rollback entries remain `not_assessed`. | No onset or confirmation time is assigned. This is scientific ineligibility in a completed study, not missing execution, zero-time recovery or a censored failure. |
| Are the saved trajectories and replay records consistent? | All 24 trajectory checks passed; the independent scoring audit checked 440,805 records without error; all three full-state and random-assignment replays passed. | Execution and integrity checks do not establish an effect or make every scientific diagnostic pass. Seed 1173 fails the informative random-control diagnostic with seven choice batches against eight required. |
| Did the numerical fault reduce performance during development? | The two earlier T4 seeds show clean-minus-faulty addition gaps of 9.77 and 9.38 points and pre-fault declines of 6.25 and 5.08 points, with independent scoring agreement. | These are development observations. The smaller fresh-run deficits do not reproduce their magnitude or establish a population-wide training effect. |
| How often does the fixed faulty verifier award incorrect credit at inference? | Sixteen implementations, eighty shared questions each and 1,280 main outputs, with eighteen strict false-credit events across four implementations. All outputs were independently rescored. | These are inference implementations, not sixteen RL training runs or independent model families. They do not demonstrate learned degradation or a recovery benefit. |
| How do parsing and output settings affect the inference measurement? | The labeled post-hoc parser sensitivity changes the false-credit count from eighteen to fifty-four on the same outputs. A selected setting diagnostic adds 160 outputs for two existing implementations. | The strict main metric remains primary for that study. The diagnostics are exploratory and do not create additional independent models. |

The main inference design was amended from 128 to eighty questions after partial collection because aggregate resource forecasts exceeded the free allocation. It retained the first ten predetermined complete task blocks without selecting by correctness. The original specification, amendment, all retained outputs and failed-attempt receipts remain available. The two transport interruptions used identical retries of unobserved responses, retaining the first returned outputs.

## Relationship to the recovery plan

The planned fixed-endpoint question is complete. It compares permanent verifier correction with continued training against restoration of the complete last-clean state followed by corrected training. The analysis preserves the declared three seeds and the 2,048 common addition-question sampling units. It uses 19,999 joint question resamples with the frozen bootstrap seed, alongside the separate Hoeffding sensitivity bound and the three-test Holm family for seed-specific addition tests.

The operational recovery-time question is distinct. Its frozen eligibility rule failed in all three seeds. Completing the remaining branches did not alter that result or authorize changing the threshold. The required three consecutive scheduled evaluations apply only after eligibility. All reported recovery-time fields remain unassigned, while the fixed endpoint remains reportable.

Complete-state replay compares the corresponding clean round-35 state with rollback at external round 65. It verifies the saved model, optimizer, scheduler, random state, data cursor and update step. The clean control at external round 65 retains 65 rounds, whereas rollback retains 35 clean rounds. The evidence cannot isolate a weight-reset mechanism or claim equal token, update, wall-time or monetary budgets from equal rollout rounds.

The fresh training study uses one pinned Qwen2.5-0.5B-Instruct model. The sixteen-implementation study supplies separate evidence about inference scoring and output behavior. The paper keeps these settings distinct and makes no broad claim that the training result holds across all those implementations.

## Course and feedback mapping

The recovered course materials permit reliability analysis, evaluation protocols and meaningful extensions under Track A. The documented feedback asks for a precise gap, relevant prior work, baselines, meaningful metrics and concrete evidence. The completed evidence addresses those points as follows. A detailed final grading rubric was not supplied, so this mapping is not a score certification.

| Requirement | Completed report content | Evidence relative to repository root |
| --- | --- | --- |
| Research question and bounded contribution | A frozen comparison of corrected continuation and complete-state rollback after a specified numerical fault, with a separate account of inference scoring behavior. | `paper/RLVR_Verifier_Study.md`; `docs/T4_RECOVERY_PROTOCOL.md` |
| Prior work and clear gap | Numerical verifier faults, noisy rewards, coding-environment repair and history effects, with no first-study or new-algorithm claim. | Paper Introduction and Related work; `docs/RELATED_WORK.md` |
| Real training and relevant controls | All three fresh seeds under clean, never-fixed, continuation, rollback and random-control branches, plus separately identified two-seed development evidence. | `results/completed_research_20261201/report/endpoint_counts_and_rates.csv`; `docs/QUALIFICATION_RESULTS_T4.md` |
| Meaningful metrics | Strict and numeric accuracy, pre-fault loss, clean gap, fault exposure, random-control informativeness, screen retention, actual updates and resource use. | Completed report tables and CSV files; inference `analysis_v2/endpoint_summary.csv` |
| Preserved unsuccessful outcomes | All seeds remain included; all recovery-time entries are `not_assessed`; seed 1173's informative random-control diagnostic failure is explicit. | `results/completed_research_20261201/report/recovery_diagnostics.csv`; `report/fault_and_random_exposure.csv` in the same package |
| Statistical interpretation | Question-level conditional primary interval, separate sensitivity bound, fixed three-test Holm family, exploratory labeling and no equivalence or seed-population claim. | `results/completed_research_20261201/frozen_analyses/primary/primary_analysis.json`; paper Methods and Limitations |
| Stress tests and follow-up | Eight inference strata, format and cap diagnostics, all enrolled implementations, and separately labeled parser and provider-setting sensitivities. | `studies/verifier_susceptibility_20261130/` |
| Reproducibility | Frozen specifications, saved raw-evidence references, independent scoring, complete-state replay, exact tables, manifest hashes and unchanged reporting inputs. | `results/completed_research_20261201/`; `docs/REPRODUCIBILITY.md` |
| Concrete written report | A self-contained full paper integrating the completed endpoint, discovery failures, diagnostic limits and separate inference findings. | `paper/RLVR_Verifier_Study.md`; `docs/FINAL_RESULTS_20261201.md` |
| Individual responsibility | The project author remains responsible for understanding and defending the methods, analyses, citations and results. No division of labor is inferred from an account name. | Repository history, preserved course requirements and submission materials |

## Scientific limits of the completed report

The training evidence covers one small instruction model, one numerical fault family, synthetic decimal arithmetic, three fresh fixed seeds and one post-discovery budget. The inference comparison broadens the observed output settings but supplies no additional training replication. Question-sampling uncertainty does not quantify generality across model families or training seeds. Screening, subtraction and trajectory intervals remain exploratory.

The central contribution is a reproducible, fully reported comparison whose fixed-endpoint result is uncertain and whose recovery-time eligibility fails. The report also separates successful audit checks from unsuccessful scientific diagnostics and shows why an inference false-credit count depends on output and scoring rules. These are completed findings with stated limits. Their scientific relevance must be judged against related work and the narrow training setting. Neither the completed run nor the number of inference implementations establishes publication acceptance or a particular grade.
