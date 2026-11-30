# Course requirements and report wording audit

Reviewed 30 November 2026. This is a source and prose audit. It makes no new empirical claim from the incomplete research experiment and does not alter any frozen scientific source, run, endpoint, or analysis.

## Directly recovered instructor guidance

The original instructor file was read in full through Library, rather than relying on an earlier assistant summary.

- File `1-logistics.pdf`, 56 PDF pages, authored by Jinghui Chen and titled *IST 597: Advances in Generative AI and Applications, Course Logistics*.
- Library ID `libfile_fde3_f-c5a6df36eea48191a746cf7322bff508_c8a934a95270819192e7e78c42524c08`.
- File ID `file_00000000b05481f5b10a4cba67aa8186`, version `0`.
- The course is the Fall 2026 course meeting Fridays 1–4 pm in Westgate E208. The file identifies Canvas course `2484548` and the course website `https://jinghuichen.github.io/IST597-26Fall/`.

| Source location | Verified requirement | Consequence for this submission |
|---|---|---|
| Slide 6 | Evaluation plans include task metrics, baselines, stress tests and cautious interpretation; communication includes reports, reproducible code and presentations or demos. | Include evidence from the controlled experiment, documented controls and limitations. Passing software checks is supporting implementation evidence. |
| Slide 7 | Final project 50%, technical tutorials 30%, teamwork/peer feedback 10%, attendance/participation 10%. | Do not borrow weights from another IST 597 course or an earlier year. |
| Slide 9 | A begins at 93. | This threshold alone does not determine the score needed on this submission. No current grade calculation was performed. |
| Slide 10 | Students remain responsible for accuracy, originality, citations, code, analysis and results and must be able to explain and defend submitted work. | The final package should include enough explanation for the student to understand the experiment and its actual findings. Do not invent results or citations. |
| Slide 11 | Projects may be individual or in teams of two; expectations are higher for two-person teams. | Clearly identify this project's actual authorship and contribution. |
| Slide 13 | Final presentation demonstrates the completed system or findings. Final report follows a conference-paper or technical-system-report style. Each student documents individual contributions. | Final delivery needs a self-contained report plus presentation or demonstration, with contribution information. |
| Slide 15 | Research projects may develop a method, design an evaluation protocol, conduct a reliability/safety analysis, or meaningfully extend prior research. | The continuation-versus-complete-state-rollback study fits the research track if its contribution and supporting evidence are clear. |
| Slide 17 | Research should advance understanding of existing methods; conference/journal papers are a future goal. | A positive finding or accepted publication is not stated as a course requirement. |
| Slides 18, 19 and 21 | Explain meaning, novelty or impact, feasibility, resources, deliverables and success measures. For research, identify current-method weaknesses and the aspect advanced. | Explain why the controlled comparison adds knowledge beyond existing verifier-noise and repair work. |
| Slide 22 | No class-specific computational resources are available; free API and Colab resources are limited. | A justified, reproducible scope is consistent with the course. The slides do not require models from every provider. |

The official Fall 2026 departmental overview corroborates the evaluation and communication requirements:

`https://ist.psu.edu/current-students/graduate-students/course-and-thesis-scheduling/advances-in-generative-ai-and-applications`

The search tool returned the course overview with full text (source `turn836845777search0`). Direct opening returned HTTP 403. The separate instructor course website also could not be opened. Search returned old 2021 and 2022 adversarial-ML courses; their policies are not applicable to this course and were excluded.

## What remains unavailable

No detailed final marking rubric, final deadline, final page limit, presentation duration, or later private instructor feedback was recovered from the searched files. The Personal Context tool returned that it was unavailable for this conversation. The slides direct students to Canvas for the detailed schedule. Full rubric compliance and a particular grade cannot be certified from the available information.

The midterm assessment's reference to a typical 2–4-page ACM report concerns the midterm; it is not verified as a final-report page limit.

No recovered course instruction requires coverage of every free model or every provider. Additional inference-only API calls would not test the current study's training-state recovery question. A second independently qualified trainable model family could broaden the eventual scientific scope, but is not a substitute for completing the current controlled experiment.

## Submitted study commitments

The submitted midterm was read directly from:

- `IshanSB_CapabilityRegressionUnderSystematicVerifierErrorsInRLVR (2)(2).pdf`.
- Library ID `libfile_fde3_f-9afb20e59fa88191a1ab28462c48e5f2_c8a934a95270819192e7e78c42524c08`.
- File ID `file_00000000bea08212a97025ec489f33f1`, version `0`, four pages.

Section 1.2 makes persistence and continuation-versus-rollback primary and spread secondary. It defers the repair-time sweep and prefix probe. It replaces a point-of-no-return claim with non-recovery within a specified finite budget.

Section 1.2 specifies a five-percentage-point margin sustained for **three consecutive evaluations**, subject to formatting, baseline, exposure, precision and deficit checks. Section 3.3 permits reporting no reproducible deficit before expanding recovery experiments. A missing qualifying discovery deficit leaves recovery time unassigned, rather than proving instantaneous recovery or failed recovery.

The current frozen `docs/T4_RECOVERY_PROTOCOL.md` also specifies **three consecutive scheduled checkpoints**. The methods auditor confirmed the same in `recovery_diagnostics` in `scripts/analyze_experiment.py`. Any interim prose saying two is a reporting error, not a protocol amendment. Correct that prose without changing frozen code or labeling a protocol change. The local protocol copy at `deliverables/RLVR_Continuation_Package_2026-11-30/protocol/T4_RECOVERY_PROTOCOL.md`, line 65, was independently inspected in this review.

## Contribution boundary and verified related work

The defensible contribution is a controlled comparison of permanent verifier correction with continuation against restoration of the complete last-clean training state, with independent retention measurements and explicit resource accounting. This is a comparison of strategies that jointly differ in model state, optimizer state, scheduler state and replayed data. It cannot isolate a weight-reset mechanism.

Primary sources directly opened and relevant sections inspected:

1. Egashira et al., *Delay, Plateau, or Collapse: Evaluating the Impact of Systematic Verification Error on RLVR*, `https://arxiv.org/html/2605.02909v2`. Section 4.4 examines asymmetric numerical false positives and Section 4.6 studies alternation of faulty and exact verification. Source references `turn532881243view0` and `turn683833959view1`.
2. Lu et al., *Online Environment Repair for Coding Agents*, `https://arxiv.org/html/2611.32037v1`. Section 6.3 and Table 3 include an 80-step rescue from a corrupted checkpoint and discuss persistent held-out exploitation. Source references `turn532881243view1` and `turn683833959view0`. No match for the word rollback appeared in the tool's full-text search, but a lexical search cannot prove novelty.
3. Shao et al., *Spurious Rewards: Rethinking Training Signals in RLVR*, ICML 2026, `https://proceedings.mlr.press/v306/shao26d.html`. The official proceedings page documents model-dependent benefits from random rewards and the need for evaluation beyond one model family. Source `turn532881243view2`.

These sources rule out broad first-ever claims for systematic verifier faults, training-time mitigation or post-corruption repair. The narrower complete-state rollback comparison is a candidate contribution. This focused review does not establish priority across all literature.

## Independent audit of the newest interim report prose

Reviewed `deliverables/RLVR_Study_Report_2026-11-30.md`, the equivalent Library report, and the report-building source. The report identifies itself as interim and correctly avoids reporting an incomplete three-seed primary endpoint. Its limitations generally align with the frozen study. No new numerical finding was inferred in this prose audit.

Required corrections or safeguards for its next revision:

1. State the recovery criterion explicitly as **three consecutive scheduled evaluations**. Remove any retained wording elsewhere that says two. The local Markdown inspected in this pass omitted the consecutive-check number rather than stating two; every regenerated output should be checked consistently.
2. Refresh the active-runtime and active-monitor statements from current evidence. The report's statements about an active monitor and a later observed training round are time-specific. They must not be carried into a new dated report without re-verification. Label observations with their timestamp and distinguish saved evidence from live output.
3. Keep qualification outcomes and fresh-study outcomes separate in the abstract, main result tables and figures. Do not describe qualification as completed confirmation or let its larger deficits stand in for the completed research endpoint.
4. Replace any unconditional claim that the four gaps are solved with a factual statement of the design changes and the observed checks. Randomization opportunities, realized exposure, competence-screen sizes and final interval widths still require completed-run evidence. The existing table's remaining-limit column is necessary.
5. Keep the distinction between performance loss from pre-fault and a gap relative to a clean trained control. Slower improvement relative to clean is not automatically loss of previously demonstrated competence.
6. Preserve conditional language about the statistical estimand. Question-level intervals for three fixed policy pairs do not estimate variation over newly trained seeds. Neither 6,144 seed-question rows nor repeated checkpoints are independent training replications.
7. Avoid suggesting that the qualification-versus-fresh-run difference establishes a selection mechanism. It motivates reporting development selection and fresh-study variability; causal explanation needs additional evidence. Suggested wording: “The difference between development and fresh-study measurements illustrates why qualification findings must be checked on new seeds and test questions.”
8. Equal rollout rounds must not be described as equal compute or greater efficiency. Report generated tokens, actual updates, runtime and restoration overhead; retain discarded work in total costs.
9. If the discovery gate fails, report recovery time as **not assessed under the prespecified gate**. Right-censoring applies when a qualifying loss exists but recovery is not observed within follow-up, not when eligibility to measure recovery was absent.
10. A complete final paper should state what was measured, what remains unresolved, and what the controlled setting permits readers to conclude. Avoid promising acceptance, a perfect score, broad model generality, or an absence of weaknesses.

No experiment, remote service, repository, or frozen analysis was mutated by this review.
