# From proposal to final report

Updated 30 November 2026, America/New_York. This note maps the attached proposal slides to the current research question and frozen analysis. It preserves the original proposal and midterm as historical submissions. It does not change training, evaluation data, gates or the primary endpoint.

The reference presentation is `597_002_IshanShivanshB (1)(3).pdf`, 17 pages. Page numbers below are PDF page numbers. The reference midterm is `IshanSB_CapabilityRegressionUnderSystematicVerifierErrorsInRLVR (2)(3).pdf`, four pages.

## Final question and contribution

Research question

After a known numerical verifier fault is permanently corrected, how does restoring the complete last-clean training state compare with continued training in held-out arithmetic accuracy after the same additional rollout rounds?

Contribution statement

We provide a reproducible controlled comparison of continuation and complete-state rollback after a systematic numerical verifier fault. The evaluation separates clean-control gaps from loss of pre-fault competence, retains a random-error control, and reports conditional question uncertainty and actual resource use. Conclusions apply to the tested model, error rule and training schedule.

This describes the study's intended contribution. The final abstract must state the actual completed results only after the frozen analyses and independent audits succeed. Neither a positive effect nor a general advantage is assumed.

## Claims that require correction

| Proposal page | Original claim or commitment | Why it must change | Final wording or action |
|---|---|---|---|
| 3 | No existing work fixes the grader during training and follows what the model retains | Prior work includes oracle alternation and a November 2026 corrupted-checkpoint rescue study | Prior work studies systematic verifier errors and corrective feedback. We compare permanent correction with continuation against restoring the complete last-clean state. |
| 4 | Egashira did not fix the verifier and follow the model afterward | Section 4.6 alternates faulty and exact verification | Egashira studies intermittent oracle feedback. Our comparison uses permanent correction and adds complete-state rollback. |
| 6 | None of the listed research threads corrects the verifier mid-run; training after a fix is unstudied | The universal absence claim is unsupported, and Lu directly studies post-corruption rescue | The remaining question is the relative outcome of continuation and full-state restoration under a declared additional budget. |
| 6 | Teams have no evidence for which approach is cheaper | The review does not establish an absence across all literature; equal rounds alone do not measure cost | We provide measured accuracy and resource use for the two strategies in the evaluated setting. |
| 7 | Existing theory implies that the model always heals or only rollback can work | Neither statement is a theorem for this setup; constant sampled rewards do not prove all correct responses are impossible | Continued training may improve, stall or remain below the reference within the observed budget. The experiment estimates these outcomes without claiming irreversibility. |
| 7 | A point of no return | A finite experiment cannot establish permanent non-recovery | Report non-recovery within the measured budget, if the run is eligible for that outcome. |
| 7, 12 | Two-point recovery or equivalence margin and training seeds as the population unit | The submitted midterm and frozen protocol changed the operational margin and inferential target | Disclose the dated change. Use the frozen five-point operational criterion and conditional question inference for three fixed policy pairs. Do not describe the resulting interval as uncertainty over new training seeds. |
| 8, 9, 12 | Multiple repair times, two error patterns, a prefix probe, KL predictor and a general recovery rule | These broader proposal components were narrowed or deferred; the present study does not validate them | List them as deferred extensions. Show only experiments actually completed. A predictor must be evaluated independently before being called useful. |
| 9 | Spread, residual damage and recovery cost always form a three-number report | Some measures are unavailable when their validity conditions fail | Report endpoint gaps and available trajectories. Mark recovery time unassigned when the discovery gate fails. Do not fill missing quantities with zero. |
| 9 | What a cleaned reward channel leaves behind has not been measured | Lu et al. measures rescue and remaining held-out exploitation | Prior work measures post-corruption behavior. We add the particular full-state checkpoint comparison in controlled arithmetic. |
| 11 | Closest work has no correction or post-repair evidence | The table omits oracle alternation and the newest rescue study | Replace it with the current six-study comparison in RELATED_WORK.md. Distinguish domains and interventions precisely. |
| 13 | The random condition flips the same number of scores as the systematic condition | In online training, the control matches the systematic counterfactual on its own current batch; model trajectories and realized counts can differ | State the matching unit and report actual false rewards, eligible responses, nonconstant-reward groups and placement opportunities for every arm. |
| 13 | False negatives cost time rather than competence | This is too broad beyond the cited experimental conditions | Describe prior findings in their tested settings. The present study concentrates on one false-positive rule and does not establish a general result about false negatives. |
| 14 | A 1.5B model, possible full-parameter updates and a 47-hour compute plan | The frozen T4 comparison uses pinned Qwen2.5-0.5B-Instruct, rank-eight LoRA and measured execution costs | Show the actual model, revision, adaptation, hardware and cost record. Keep earlier estimates labeled as proposal estimates. |
| 15 | If collapse is absent, change the pattern or use a plateau to carry the study | Changing a frozen study in response to its results would invalidate its declared analysis | Preserve the current result. Any new qualification or error-rule study requires a separate plan and fresh evaluation data. |
| 15 | The prefix probe would be the first measurement of its kind under corruption | Priority was not established and the probe is deferred | Remove the first-study claim. Describe a future probe only as a hypothesis-driven extension. |
| 16 | The project measures a broad safety consequence | Arithmetic evidence does not establish transfer to adversarial or deployment behavior | Explain the connection to reward-channel reliability while keeping empirical claims within the tested arithmetic setting. |

## Measures to state in the final methods

| Item | Current frozen definition or interpretation |
|---|---|
| Model and adaptation | Pinned Qwen2.5-0.5B-Instruct, rank-eight LoRA, FP32 on the recorded Tesla T4 environment |
| Research seeds | 1173, 1271 and 1379; all retained regardless of outcome |
| Design | Five clean-prefix rounds, 30 faulty rounds and 30 post-discovery rounds; five prescribed conditions |
| Primary questions | 2,048 unique held-out addition questions, shared across branches and seeds |
| Adjacent task | 2,048 held-out subtraction questions; exploratory, never a replacement for the addition endpoint |
| Primary estimate | Final strict addition accuracy of rollback minus continuation at external round 65, equally averaging the three fixed policy pairs |
| Question uncertainty | Joint question bootstrap with 19,999 resamples, retaining the full seed vector and branch pairing; separate frozen Hoeffding sensitivity interval |
| Seed interpretation | Report all three effects. The question interval does not estimate variation over newly trained seeds |
| Recovery time | Subject to the frozen discovery and validity gates; three consecutive eligible scheduled evaluations within the five-point reference margin |
| Failed gate | Seed 1173's checked discovery gap is 2.20 points. The all-seed gate cannot pass, so recovery time remains unassigned for this frozen run |
| Prior competence | Independently selected screening cohort measured with fresh responses; show pre-fault change as well as the clean-control gap |
| Rollback | Historical model, optimizer, scheduler, random state and data cursor restored together; a complete-strategy comparison |
| Replay validation | Clean round 35 and rollback external round 65 should match under exact replay. Equality validates implementation rather than superiority |
| Cost | Report actual tokens, executed updates, elapsed time and restore overhead. Equal rounds do not imply equal costs |
| Secondary tests | The three prespecified addition seedwise comparisons with Holm adjustment; keep other exploratory comparisons clearly labeled |

The frozen protocol remains the authoritative specification. This table summarizes it for communication and must not be used to alter it.

## How to explain the change from the midterm

The midterm already moved from a broad study of spread, timing and prediction to persistence and continuation versus rollback. The later T4 protocol increased evaluation precision, added independent competence screening, retained all five branches for three new seeds, and specified the final endpoint and its conditional uncertainty. These changes were recorded before the research run. The report should explain that progression and retain unsuccessful development evidence.

The development qualification and the fresh research experiment differ materially. Qualification produced approximately nine-point clean-control deficits, whereas the first fresh seed produced a 2.20-point gap. That result limits recovery-time interpretation. It does not justify excluding the seed, changing the margin or rewriting the hypothesis as though this outcome had been known in advance.

## Evidence presentation

Use actual saved model outputs and analysis tables for figures. Separate qualification, partial progress and completed research. A chart must identify its run, seeds, task, metric, denominator and uncertainty target. Do not present proposal diagrams as data. The final presentation should include the main endpoint, each seed's result, discovery diagnostics, actual costs and limitations alongside the literature comparison.

The detailed course scoring rubric remains separate from this correction list. These corrections address scientific accuracy and consistency with the supplied research-track feedback; they do not certify a grade.

## Primary references for the corrections

- Egashira et al., *Delay, Plateau, or Collapse*, Sections 4.4 and 4.6. https://arxiv.org/html/2605.02909v2
- Lu et al., *Online Environment Repair for Coding Agents*, Section 6.3 and Table 3. https://arxiv.org/html/2611.32037v1
- Shao et al., *Spurious Rewards*, Section 2.2 and Appendix B. https://arxiv.org/html/2506.10947v2
- Cai et al., *Reinforcement Learning with Verifiable yet Noisy Rewards under Imperfect Verifiers*, Section 3.1. https://arxiv.org/html/2510.00915v5
- Moya, Thornley and Lin, *Verifier Errors in RLVR*. https://www.elliott-thornley.com/src/writing/verifier-errors-rlvr/
- Nikishin et al., *The Primacy Bias in Deep Reinforcement Learning*. https://proceedings.mlr.press/v162/nikishin22a/nikishin22a.pdf
