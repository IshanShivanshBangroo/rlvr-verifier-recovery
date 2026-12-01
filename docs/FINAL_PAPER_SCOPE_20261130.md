> Historical scope as of 30 November. Superseded by [the completed final scope](FINAL_PAPER_SCOPE_20261201.md). The original assessment below is preserved.

# Final paper scope and evidence, 30 November 2026

The completed paper reports two development training runs and a separate inference study of sixteen model implementations on eighty shared arithmetic questions, followed by two clearly labeled post-hoc diagnostics. It answers narrower questions about measured training regression, numerical false-credit exposure and the effect of evaluation choices. It does not complete or replace the previously frozen continuation-versus-full-state-rollback endpoint.

This dated scope note supersedes earlier descriptions of the planned recovery comparison as the paper's completed contribution. The original proposal, midterm submission, frozen protocol, saved partial run and earlier assessments remain part of the record. The narrowed report is an honest account of completed evidence, not a claim that the original research plan was fulfilled in full.

## Completed questions and boundaries

| Question | Completed evidence | What it does not establish |
|---|---|---|
| Did the numerical fault reduce performance in the completed development runs? | Seeds 173 and 271 show clean-minus-faulty addition gaps of 9.77 and 9.38 percentage points, and pre-fault declines of 6.25 and 5.08 points. Independent scoring agrees with saved records. | A training-seed population effect, broad capability loss, or the same magnitude in fresh runs. |
| How often do actual outputs receive incorrect credit under the fixed numerical rule? | All sixteen implementations have eighty scorable outputs. Eighteen false-credit events occur in four implementations. All 1,280 outputs were independently rescored. | Sixteen independent model families, sixteen RL training runs, a general ranking, or a recovery benefit. |
| How do format and output limits affect this measurement? | Strict and numeric accuracy, cap hits and false credit are jointly reported. A separately labeled post-hoc parser sensitivity changes the descriptive false-credit count from eighteen to fifty-four on the same outputs. A selected provider-setting diagnostic adds 160 outputs for two existing implementations; both have zero cap hits under the changed requests. | A replacement of the main strict metric, a prespecified confirmatory parser comparison, or a claim that the additional errors were learned during training. |
| Does the available fresh training diagnostic reproduce the development magnitude? | Seed 1173 has a 2.20-point clean gap and a 0.88-point pre-fault decline whose question interval includes zero. | A complete three-seed study, proof of no regression, or a completed recovery endpoint. |

The main inference design was amended from 128 to eighty questions after partial collection because aggregate resource forecasts exceeded the free allocation. It retained the first ten predetermined complete task blocks and did not select by correctness. Both specifications and all outputs are preserved. Two transport interruptions required identical retries of unobserved responses; the first returned outputs are retained. These facts are disclosed in the paper and collection record.

## Relationship to the original recovery plan

The original frozen primary endpoint is final addition accuracy for full-state rollback minus continuation, conditional on the three prescribed fresh-seed policy pairs after the specified repair budget. Those complete endpoint records have not been verified. Neither the completed development runs nor the later inference study supplies that missing endpoint.

The separate operational recovery-time measure additionally requires the discovery threshold to hold in every research seed. The saved seed-1173 discovery gap fails that requirement. Recovery time remains unassigned, rather than zero or evidence of permanent failure. Completing the rest of the frozen run would still permit the endpoint comparison; it would not erase this failed recovery-time gate.

See [ACTIVE_T4_STUDY.md](ACTIVE_T4_STUDY.md), [T4_RECOVERY_PROTOCOL.md](T4_RECOVERY_PROTOCOL.md) and [the preserved proposal-to-final corrections](PROPOSAL_TO_FINAL_CORRECTIONS.md). No frozen seed, question, threshold, training source or primary analysis is changed by this reporting decision.

## Course and professor feedback mapping

The recovered course slides permit reliability analysis, evaluation protocols and meaningful extensions of prior work under Track A. Their stated research goal is to advance understanding; publication is a future goal. The original feedback and midterm direction call for a precise gap, beneficiaries, relevant prior work, baselines, meaningful metrics and concrete evidence. The detailed final grading rubric has not been supplied, so a complete rubric score cannot be certified.

| Requirement | Final treatment | Evidence path relative to repository root |
|---|---|---|
| Research-oriented Track A | Reliability analysis of a specified reward defect, with a measured training case and a separate evaluation protocol. | `paper/RLVR_Verifier_Study.md`; `docs/review_20261130/course_requirements.md` |
| Clear research gap and beneficiaries | Distinguish exposure, loss of reward variation, loss from pre-fault competence and the clean-control gap. This helps researchers assess whether a verifier-fault condition supports a useful training comparison. | Paper Introduction and Discussion; `docs/RELATED_WORK.md` |
| Prior work and bounded contribution | Compare numerical verifier faults, noisy rewards, random rewards, coding-environment repair and history effects. No first-study or new-algorithm claim. | Paper Related work and References; `docs/RELATED_WORK.md` |
| Real training and appropriate controls | Completed exact, systematic and count-matched-on-own-batch random conditions in two development seeds. Report the limitations of unequal realized exposure and update counts. | `results/qualification_analysis_t4_local/qualification_analysis.json`; `docs/QUALIFICATION_RESULTS_T4.md` |
| Meaningful outcome metrics | Separate strict accuracy, numeric accuracy, pre-fault loss, clean gap, false credit, cap failures, reward-variation loss and actual update counts. | Paper Tables 1–7; `studies/verifier_susceptibility_20261130/analysis_v2/endpoint_summary.csv` |
| Stress tests and diagnostic follow-up | Eight arithmetic strata, positive and negative subtraction references, and complete reporting for all enrolled implementations. Post-hoc parser and provider-setting sensitivities retain the main metric and all original outputs. | `studies/verifier_susceptibility_20261130/v2/protocol.md`; `studies/verifier_susceptibility_20261130/parser_sensitivity/`; `studies/verifier_susceptibility_20261130/reasoning_sensitivity/` |
| Uncertainty and cautious interpretation | Paired question intervals conditional on saved policies/settings, explicit development status, resource amendment, zero-event upper bounds and partial follow-up disclosure. | Paper Methods and Limitations; `docs/CONFIRMATORY_PRECISION.md`; study analysis files |
| Independent checks and reproducibility | Independent numerical rescoring, separate interval reproduction, raw response provenance, frozen specifications and archive restoration without new calls. | `studies/verifier_susceptibility_20261130/README.md`; `analysis_v2/independent_audit.json` within that study; training audit records |
| Concrete report and presentation | Self-contained conference-style manuscript with numeric tables, plots, exact implementation identities and limitations; a presentation of the same completed findings. | `paper/RLVR_Verifier_Study.md`; separately supplied `RLVR_Final_Presentation_2026-11-30.pptx` and its PDF |
| Individual responsibility and contributions | Author remains responsible for understanding and defending code, analyses, citations and results. Repository history and evidence establish performed work; they do not justify inventing an individual contribution statement. | `docs/review_20261130/course_requirements.md`; repository history and final submission materials |

## Readiness assessment

This evidence supports a substantive, reproducible course research report. Its strongest completed contribution is the combined account of training effects and measurement dependence, including cases where zero strict false credit reflects formatting or a restricted output budget. The post-hoc parser result is an explanatory sensitivity analysis on the saved responses, not a new population-level finding.

A conference submission would still need to justify significance against closely related work and the limited scale of the training evidence. Additional independent training replications, another task or a validated mechanism could strengthen that case. More endpoint names alone do not establish broader training generality. Neither this assessment nor any experiment count guarantees a grade or acceptance.

