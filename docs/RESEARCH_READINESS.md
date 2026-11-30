# Research readiness assessment

Assessment date: 29 November 2026 (America/New_York).

**The project contains real, auditable training results and substantial implementation progress. It is not yet a completed confirmatory study of capability regression, persistence or recovery, and the current evidence is insufficient for a standalone paper claiming those effects.** An inconclusive result is a legitimate course-project outcome when its design, evidence and limits are reported accurately.

## What the course and the submitted plan require

The instructor's midterm instructions supplied in the conversation ask for the topic and goals, implementation attempts and roadblocks, initial results or a prototype, and a plan for further validation. They specify standard ACM formatting and typically two to four pages. They do not require a positive finding, a particular reference count or coverage of every model provider.

The professor's original course slides were recovered as `1-logistics.pdf`, titled *IST 597: Advances in Generative AI and Applications*, by Jinghui Chen. This is direct course guidance, not a reconstructed quotation from an earlier assistant response.

- Slide 15 permits a new method or adaptation technique, a new evaluation protocol or benchmark, a reliability or safety analysis, or a meaningful extension of prior research.
- Slide 17 states the research aim: "Advance our understanding on existing GenAI methods." It lists "Deliver: Research (report)" and "Future Goal: conference or journal papers."
- Slide 19 asks what is novel, what weakness or problem in current methods is addressed, and how the proposed idea could advance those methods. A proposed benchmark must justify why the task is difficult to measure or inadequately covered by existing approaches.
- Slides 18 and 21 require a meaningful, feasible scope, concrete deliverables and a way to measure success. Slide 22 explicitly acknowledges limited free API and Colab resources and no dedicated class compute.

The direct implication is that a working repository and successful tests alone do not fulfill the research ambition. The report must explain an evidence-backed insight about the methods being studied. The observed reward-signal erasure and nearly degenerate random control provide bounded diagnostic findings, but the main recovery question remains unresolved. Publication is described as a future goal, not a mandatory accepted paper.

The official Fall 2026 course overview also emphasizes metrics, baselines, stress tests, cautious interpretation and reproducible communication, and lists a final report and presentation or demo. The detailed final grading rubric and any later private instructor feedback remain unavailable, so complete final-rubric compliance cannot be certified.

The latest submitted midterm narrows the earlier proposal. Its Section 1.2 makes persistence and continuation versus rollback primary, with spread secondary. It defers repair-time sweeps and the prefix probe. It proposes a five-percentage-point recovery margin for three consecutive evaluations, subject to baseline, exposure, precision and deficit checks. Section 3.3 explicitly permits reporting no reproducible deficit before expanding the recovery study. The original proposal describes workshop submission as a stretch goal.

| Submitted plan or course expectation | Evidence now available | Assessment |
|---|---|---|
| Advance understanding through a meaningful extension or analysis | Observed reward-signal erasure, diagnosed random-control degeneracy and a bounded inconclusive recovery comparison | Relevant diagnostic evidence; the central recovery question still needs an informative study |
| Implement controlled clean, faulty and repaired training | Five branches in each of two Qwen training seeds; actual parameter updates and false rewards | Completed at development scale |
| Validate checkpoint restoration | Exact full-state replay in both seeds, including optimizer, scheduler, random state and data cursor | Completed as an implementation check |
| Establish training feasibility | Completed 50-round CPU benchmark and complete two-seed CPU matrix | CPU feasibility demonstrated; T4 training throughput remains unmeasured |
| Establish a fault-caused deficit | Addition at discovery: faulty 28/32 in both seeds, versus clean 26/32 and 27/32 | Target deficit not demonstrated |
| Measure persistence and compare recovery | Complete trajectories and paired endpoint estimates | Exploratory comparison completed; persistence and recovery superiority unresolved |
| Evaluate spread | Held-out subtraction evaluated throughout, with a fixed subtraction demonstration in the prompt but no subtraction training rewards | No established spread effect |
| Track previously reliable competence and repeated sampling | Historical pass@8 exists; new checkpoints use greedy evaluation with reliability screening disabled | Still needed for those claims |
| Final report, code, curves and presentation | Auditable code, raw records and figures available | Final conference-format report and presentation not yet produced |

## What was actually run

The main run is `20261130T002637Z-development-66b8131c`. It used Qwen2.5-0.5B-Instruct, two seeds, five branches, FP32 and rank-eight adaptation on CPU. Its 196 executed rollout rounds produced 108 optimizer updates, 1,568 training responses and 2,944 evaluation responses. End-to-end runtime was 60.64 minutes. Evaluation repeatedly used the same 32 addition and 32 subtraction problems; response count must not be presented as the number of independent test problems.

All 24 main record-audit checks pass. Independent rescoring found zero discrepancies in all 4,512 main-run records and all 1,376 records from the other completed new runs. The ten final checkpoints and six frozen source files pass their provenance checks. The historical T4 pilot remains a separate inference-only experiment.

The fault was active: each shared faulty prefix assigned eight false rewards across four training questions. In one seed, two groups changed from clean rewards `[0,1,0,0]` to `[1,1,1,1]`, eliminating the within-group advantage and causing the complete batches to skip their updates. This is an observed reward-signal effect, not evidence that a general capability disappeared.

Full-state rollback exactly reproduced the clean state at the matching replay point in both seeds. That is strong evidence that restoration works. It is not evidence that rollback is better than continuing, nor is it equality with the clean branch at the final external round.

## Statistical check added after the experiment

A supplementary analysis independently rescored all 640 final endpoint records, constructed 20 paired comparisons, and applied exact conditional McNemar tests. The four rollback-versus-continuation endpoint comparisons cover two tasks and two seeds. Addition is the target task; subtraction remains a secondary spread measure. The post-hoc multiplicity adjustment includes both tasks.

| Seed | Task | Rollback minus continuation | Exact two-sided p | Holm-adjusted p |
|---:|---|---:|---:|---:|
| 20261201 | Addition | -6.250 percentage points | 0.625 | 1.000 |
| 20261201 | Subtraction | +6.250 percentage points | 0.500 | 1.000 |
| 20261202 | Addition | -3.125 percentage points | 1.000 | 1.000 |
| 20261202 | Subtraction | 0.000 percentage points | 1.000 | 1.000 |

None of these tests establishes an endpoint advantage. Failure to reject is not evidence of equivalence or absence of an effect. The analysis is explicitly post hoc and does not convert development data into confirmatory evidence. Its within-seed inference assumes independently sampled problems and does not measure uncertainty across training seeds.

For the two rollback-versus-clean comparisons with zero observed correctness disagreements among 32 problems, the exact one-sided 95% upper bound on disagreement probability is 8.937%, under the stated sampling model. A zero-width empirical bootstrap interval therefore does not establish a five-point population equivalence claim. Full tables, input hashes and the reproducible script accompany this assessment.

## Publication assessment

Egashira et al.'s current primary PDF is published at COLM 2026 and already studies systematic false positives, reward saturation, plateaus and collapse. Lu et al.'s November 2026 preprint includes an 80-step rescue from a corrupted checkpoint and reports persistent held-out exploitation. The broad statement that post-corruption repair or persistence has not been studied is no longer defensible.

A narrower question remains useful: after a verified loss caused by a faulty verifier, does permanent verifier repair or restoration of the last clean training state recover independently demonstrated competence more efficiently? A limited literature check does not establish that this comparison is the first of its kind.

The current evidence cannot answer that question reliably because the target deficit was absent at discovery, the test set is small, there are only two training seeds, and the random control had no placement choice in 23 of 24 batches. The new study also has only one competent model family. Successful restoration and software tests demonstrate implementation quality; they do not establish scientific novelty.

A carefully bounded small or null effect could be publishable. Obtaining the expected positive result is not a requirement. The necessary improvement is a more informative experiment, not stronger wording or more citations.

## Next experiment and decision rules

1. Use separate development data to establish reliable formatting, adequate initial accuracy and sufficient fault exposure across multiple questions. Preserve all unsuccessful configurations. A baseline above the margin alone does not demonstrate prior competence on individual problems.
2. Measure how often the random control has a genuine placement choice. A control that almost always selects every eligible wrong answer cannot test the intended placement difference. Fix the randomization rule before fresh test runs and describe its matching unit.
3. Freeze the model revision, prompt, parser, numerical fault, splits, primary contrast, recovery margin and evaluation schedule. Retain the existing study as exploratory evidence.
4. Independently screen a reliable problem set, then evaluate it with fresh responses. Report the full test set as well. Distinguish a loss from the initial policy from slower improvement relative to the paired clean branch.
5. Run at least three independent training seeds and choose the test-set size using a declared precision objective. The unrun 256-problem template is a starting point, not proof of adequate power. Preserve pairing across branches and do not treat responses or checkpoints as independent training replications.
6. Record rounds, actual updates, tokens and time. Existing results compare equal rollout-round budgets, which are not equal token or elapsed-time budgets. A claim about recovery efficiency needs an explicit cost comparison. Full-state rollback also replays earlier data, so an attribution to weights or optimizer state separately needs an additional ablation.
7. If no reproducible deficit appears, report the no-deficit result for the declared setting and leave recovery time unassigned. If a deficit appears, test permanent repair, full-state rollback and the controls over at least three scheduled post-repair evaluations. Label unresolved margins honestly.

The larger development configuration, future research template and Colab notebook are prepared but unrun. They are not additional results. A second qualified model family would support a broader claim after the core comparison is informative. Extra hosted inference calls cannot substitute for controlled policy updates.

## Connected services and remaining access

GitHub setup was completed after this assessment. The repository https://github.com/IshanShivanshBangroo/rlvr-verifier-recovery was created privately under `IshanShivanshBangroo`. The user approved adding this repository to the existing connector installation, and read/write access is verified. The repository remains private, as requested. This infrastructure update adds no experimental evidence.

Cloudflare authentication, account access and the Workers AI model catalog work. The available Workers AI fine-tuning interface serves externally trained adapters; it does not expose this project's training loop and complete optimizer-state restoration. Remaining free allowance could not be verified because subscription access was denied. No paid inference or training job was launched. Cloudflare is a possible inference or presentation host, not an executed recovery experiment.

The project files are prepared for the private GitHub repository. A further qualification study has been requested; it must be reported separately from the completed results. A signed-in GPU runtime would allow benchmarking and attempting the prepared larger study; no new T4 result is claimed.

## Sources and evidence

- Jinghui Chen, *IST 597: Advances in Generative AI and Applications: Course Logistics*, `1-logistics.pdf`, slides 15, 17–19, 21–22. Original instructor guidance recovered from the supplied course materials.

- Submitted midterm: `IshanSB_CapabilityRegressionUnderSystematicVerifierErrorsInRLVR (2)(2).pdf`, Sections 1.2, 2.4 and 3.3, and Table 2.
- Original proposal: `597_002_IshanShivanshB (1)(2).pdf`, pages 7–9. Its earlier scope must not replace the submitted midterm's narrower commitments.
- Official course overview: https://ist.psu.edu/current-students/graduate-students/course-and-thesis-scheduling/advances-in-generative-ai-and-applications
- Egashira et al., *Delay, Plateau, or Collapse: Evaluating the Impact of Systematic Verification Error on RLVR*, COLM 2026: https://arxiv.org/pdf/2605.02909
- Lu et al., *Online Environment Repair for Coding Agents*, 2026 preprint, Section 6 and Table 3: https://arxiv.org/pdf/2611.32037
- Cloudflare adapter documentation: https://developers.cloudflare.com/workers-ai/features/fine-tunes/loras/
- Main results: `docs/RESULTS.md` and `results/development_training/20261130T002637Z-development-66b8131c_analysis/`.
- Supplementary statistical analysis: `results/statistical_sensitivity_20261130/`, generated by `scripts/analyze_endpoint_sensitivity.py`.
