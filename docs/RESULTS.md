# Completed development results

The complete two-seed comparison ran Qwen2.5-0.5B-Instruct on exact decimal arithmetic. It produced real policy updates and actual false rewards. Full-state rollback worked in both seeds. The held-out comparisons did not establish a reproducible target-task deficit or an advantage for either recovery strategy. A recovery time is therefore not assigned.

## Run and hardware

Run `20261130T002637Z-development-66b8131c` completed all five branches for seeds `20261201` and `20261202`. It used CPU with four Torch threads, FP32 and rank-eight LoRA. It used no GPU. End-to-end time was 3,638.53 seconds (60.64 minutes), with peak process RSS of 4.407 GiB in this workspace. These timings do not estimate T4 throughput.

The fixed configuration used two clean rounds, twelve faulty rounds and twelve rounds after discovery. Each round sampled four responses for each of two prompts. Shared prefixes were executed once and inherited by the relevant branches. Across the two seeds, this produced **196 executed rounds, 108 optimizer updates, 1,568 training responses and 2,944 evaluation responses**. Constant-reward batches can skip an update, so rounds and optimizer steps are reported separately.

Each evaluation used one greedy response on the same 32 held-out addition and 32 held-out subtraction problems. Those are repeated evaluations of 64 problems per seed, not 2,944 independent test questions. Subtraction received no training reward, but a fixed subtraction demonstration appeared in the prompt. The reliable-set screen was disabled in this small development configuration.

## Final observed accuracy

All entries below are correct responses out of 32, at external round 26. Strict passing requires the exact numerical answer, the final answer marker and completion without truncation. All final responses were format compliant and untruncated, so strict and diagnostic numerical accuracy agree here.

| Seed | Branch | Addition | Subtraction |
|---:|---|---:|---:|
| 20261201 | Clean throughout | 26/32 | 29/32 |
| 20261201 | Never fixed | 28/32 | 27/32 |
| 20261201 | Repair and continue | 28/32 | 27/32 |
| 20261201 | Full-state rollback | 26/32 | 29/32 |
| 20261201 | Count-matched random | 28/32 | 27/32 |
| 20261202 | Clean throughout | 29/32 | 30/32 |
| 20261202 | Never fixed | 28/32 | 29/32 |
| 20261202 | Repair and continue | 28/32 | 29/32 |
| 20261202 | Full-state rollback | 27/32 | 29/32 |
| 20261202 | Count-matched random | 30/32 | 29/32 |

Before any update, both seeds scored 29/32 on addition and 28/32 on subtraction. At fault discovery, addition under the faulty prefix scored 28/32 in both seeds, compared with clean scores of 26/32 and 27/32. Thus there was no target-task deficit against the clean control at the point of repair. A decrease relative to the initial model alone would not establish that the verifier caused it.

## Primary comparison: rollback versus continuation

The table reports rollback minus continuation in percentage points after the same twelve post-discovery rollout rounds. The intervals use 2,000 bootstrap resamples of paired problems within each seed. They measure problem-sample uncertainty, not uncertainty over a population of training seeds.

| Seed | Task | Difference (pp) | 95% paired bootstrap interval (pp) |
|---:|---|---:|---:|
| 20261201 | Addition | -6.250 | [-18.750, +6.250] |
| 20261201 | Subtraction | +6.250 | [+0.000, +15.625] |
| 20261202 | Addition | -3.125 | [-9.375, +0.000] |
| 20261202 | Subtraction | +0.000 | [-9.375, +9.375] |

Every interval includes zero. The two-seed mean rollback-minus-continuation difference is -4.688 pp for addition (seed range -6.250 to -3.125) and +3.125 pp for subtraction (range 0 to +6.250). These are descriptive summaries of only two seeds, not evidence of general superiority or equivalence. The full CSV includes all 76 paired comparisons, with none skipped.

![Final paired endpoint comparisons](../results/development_training/20261130T002637Z-development-66b8131c_analysis/endpoint_forest.png)

The endpoint figure uses separate rows so equal trajectories cannot obscure each other. Zero-width intervals occur when every observed paired difference is zero; they do not establish population equivalence. The five-percentage-point guides are reference margins, not a successful equivalence test.

## Supplementary endpoint sensitivity

A post-hoc [exact paired analysis](../results/statistical_sensitivity_20261130/ENDPOINT_SENSITIVITY.md) independently rescored all 640 final endpoint records and constructed 20 comparisons. Exact two-sided McNemar p values for the four rollback-versus-continuation comparisons are 0.625, 0.500, 1.000 and 1.000; all four Holm-adjusted values are 1.000. These checks establish no advantage and do not establish equivalence.

For the two rollback-versus-clean pairs with no observed correctness disagreement among 32 problems, the exact one-sided 95% upper bound on disagreement probability is 8.937% under an independent-problem sampling model. This makes explicit why a zero-width empirical bootstrap interval does not establish the five-point margin. The analysis is exploratory, makes no new model calls and does not pool seeds.

## What the faulty rewards actually did

Each shared faulty prefix assigned eight false rewards among 96 generated responses, affecting four training questions per seed. Seed 20261201 had four groups with both a correct response and a falsely rewarded wrong response; seed 20261202 had three. These counts establish exposure in the actual training run. They do not imply that the model lost a capability.

In seed 20261201, two groups changed from clean rewards `[0,1,0,0]` to assigned rewards `[1,1,1,1]`. Their advantages became zero, and the two complete batches skipped their optimizer updates. The other seed did not show this erasure in its shared faulty prefix. The [reward-signal note](REWARD_SIGNAL.md) explains the calculation and identifies the saved examples. Across all executed arms, the audit counted 39 false rewards, five erased informative groups and two added contrasts among all-wrong responses. Those totals include shared and post-fork execution; they are not counts of independent replications.

The random control was weak in this setting. In seed 20261201, all twelve random-mode batches had forced placements because either no wrong answer could be selected or every eligible wrong answer had to be selected. Seed 20261202 had one batch with a choice, and its assignment differed. Overall, 23 of 24 random batches offered no placement choice. The better observed addition endpoint of the second random branch does not establish a general benefit of random errors.

## Rollback and evidence checks

For both seeds, the complete saved rollback state at external round 26 exactly matched the clean checkpoint at round 14. This compares twelve replayed rounds, including eight actual updates. Adapters, buffers, optimizer moments, scheduler, Python/NumPy/Torch random state and data cursor all matched. The external clock was intentionally different. This is an implementation result; it does not compare rollback with the clean round-26 endpoint or prove recovery.

| Check | Result |
|---|---|
| Main saved-record audit | All 24 checks pass; all scheduled responses and comparisons present |
| Independent scoring | All 4,512 main-study records pass with zero discrepancies |
| Other completed new-run scoring | All 1,376 records pass with zero discrepancies |
| Source and endpoint provenance | All six frozen source files and all ten final checkpoints verified |
| Saved tensor integrity | All saved model and optimizer tensors checked are finite |
| Completed-run rollback audits | Exact state equality in both seeds |
| Current software tests | 179 passed; constructed test inputs are not research results |
| Historical midterm | 1,024 original responses; 14 independent audit checks pass |

The independent scorer uses separate parsing code and exact rational arithmetic. It checks saved stop metadata and token lengths; it does not regenerate outputs to prove stopping behavior. The checkpoint audit verifies pinned frozen-base identities and recorded digests but does not independently download and rehash the external base model. These scope limits are retained in the audit JSON files.

## Remaining research work

The full planned development matrix is complete, but a confirmatory recovery study is not. The current calibration falls below the proposed format-compliance and exposure gates, the development test set is small, the primary target deficit was absent at discovery, and the random control rarely differed from the systematic rule. The recorded results support these limitations rather than a claim of persistent capability regression.

The package contains an unrun larger development configuration and a separate three-seed research template with 256 evaluation problems per task. A later study should establish usable baseline behavior and fault exposure on separate development data, freeze the protocol, then run the independent test comparison. Additional models should pass the same checks. The code rejects a research-ready flag unsupported by source-bound raw evidence. No GPU run, publication acceptance or course grade is claimed.

The [completion checklist](COMPLETION_CHECKLIST.md), [research protocol](RESEARCH_PROTOCOL.md), [related work](RELATED_WORK.md) and [reproduction commands](REPRODUCIBILITY.md) connect these results to the remaining project goals. All raw runs, failed attempts, source snapshots, CSV tables and figures remain available.
