# Original 0.5B recovery study

## What changed on problems the model could already solve?

Before training, I drew eight responses on each of 128 separate addition problems. I retained a problem if at least seven answers were strictly correct. I then scored fresh greedy responses at each checkpoint. On these screened problems, the faulty branch lost five, three and four correct answers between rounds 5 and 35. Clean training gained two, lost two and retained its initial count, respectively. On the full 2,048-question panel the faulty branch changed by −18, +13 and 0 correct answers. A gap from clean can therefore reflect slower gains as well as an absolute loss.

| Seed | Screened | Pre-fault 5 | Clean 35 | Faulty 35 | Clean 65 | Never fixed 65 | Continue 65 | Rollback 65 | Random 65 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1173 | 106 | 104 | 106 | 99 | 106 | 96 | 106 | 106 | 106 |
| 1271 | 104 | 103 | 101 | 100 | 104 | 93 | 103 | 101 | 103 |
| 1379 | 105 | 104 | 104 | 100 | 103 | 95 | 105 | 104 | 104 |

These are counts of correct answers. The screened set varies by seed. Counts across seeds can refer to the same problem. These data describe the selected problems and cannot establish that they are more vulnerable than unscreened problems.

| Screened gap from clean, pp | Faulty 35 | Never fixed 65 | Continue 65 |
|---|---:|---:|---:|
| 1173 | −6.60 [−11.32, −2.83] | −9.43 [−15.09, −3.77] | 0.00 [0.00, 0.00] |
| 1271 | −0.96 [−2.88, 0.00] | −10.58 [−16.35, −4.81] | −0.96 [−2.88, 0.00] |
| 1379 | −3.81 [−7.62, −0.95] | −7.62 [−13.33, −2.83] | +1.90 [0.00, +4.76] |

These archived 95% pointwise intervals resample paired problems within each seed 2,000 times. The zero-width interval for seed 1173 reflects perfect observed accuracy on both arms. It supplies no population equivalence guarantee. At discovery the full-panel deficits from clean were 2.20, 1.17 and 1.71 pp. None exceeded the required five points. The specified recovery-time analysis therefore remained ineligible. A selected subset cannot override the full-panel rule.

## What did the random control change?

For each random batch I counted how many eligible wrong answers the faulty verifier would have rewarded on that batch, then sampled that many without replacement. In 43 of 90 batches the count was zero. In 19 it included every eligible error. Of the 28 batches with a choice, five reproduced the same assignment and 23 changed it. The random branch received 245 false rewards, compared with 279 on the systematic branch over rounds 6–35. The policies produced different outputs, so these trajectories cannot isolate the causal effect of placement. At discovery the random branch trailed clean by 12, 1 and 4 correct answers. The systematic branch trailed by 45, 24 and 35.

| Round 65 addition contrast | Correct in first arm | Correct in second arm | Difference in pp | Archived 95% interval |
|---|---:|---:|---:|---:|
| Rollback vs continue | 5,619 | 5,610 | +0.146 | [−0.456, +0.749] |
| Rollback vs clean | 5,619 | 5,590 | +0.472 | [−0.277, +1.221] |
| Continue vs clean | 5,610 | 5,590 | +0.326 | [−0.163, +0.830] |
| Never fixed vs clean | 5,013 | 5,590 | −9.391 | [−11.003, −7.780] |
| Random vs clean | 5,591 | 5,590 | +0.016 | [−0.407, +0.456] |

Each arm produced 6,144 responses on 2,048 shared questions across three fixed histories. The archived 19,999 draws resampled questions jointly across histories. Only the first contrast was primary. Its conservative Hoeffding sensitivity interval was [−5.856, +6.149] pp. All comparisons with clean are exploratory and pointwise. The subtraction contrasts and full precision estimates are in `strict_endpoint.csv`.

## What was feasible?

Both development seeds, 173 and 271, passed the exposure, placement and deficit checks. The preparation audit found zero overlapping operand pairs between 4,768 proposed and 1,568 prior pairs. A separate development replay of a single update on 64 rollouts matched the training responses, full logical post-update state and greedy evaluation. In the research run, all 5,760 rollback training task, token and reward records matched their clean counterparts from rounds 6–35. At round 65 rollback reproduced the round-35 clean token sequences for 12,288 regular test responses and 315 screened responses. These checks compare recorded outputs. They do not certify tensor identity for each research checkpoint.

Across three histories the 90 post-discovery rounds per arm produced 64 optimizer updates and 48,980 generated tokens for continuation versus 69 updates and 49,261 tokens for rollback. Recorded training rounds took 881.76 and 945.75 seconds respectively. These measurements exclude evaluation and checkpoint operations. Rollback also incurred the original faulty rounds before restoration.

The early plan proposed a 50-step clean throughput study, a natural-language neighbor and repeated-sampling endpoint accuracy. I found no matching 50-step benchmark receipt in this archive. The subsequent frozen protocol specifies rank-8 LoRA, adjacent-task subtraction and one greedy response per evaluation item. The eight screening draws served only to select problems. The midterm's 1.5B GSM8K pass@8 of 21/32 belongs to a separate inference pilot. It is excluded from the audited training outcomes here. No trained pass@8, full-parameter comparison or broad word-problem transfer claim follows from this study.

## Evidence and repeatability

Run `python original_final_accounting/check_original.py /path/to/original` from the project directory. Supply the extracted private original directory containing `results/`. The script verifies raw input hashes, reconstructs the screening selections, checks response counts and random assignments, compares replay outputs, and exports existing archived intervals. It performs no model calls or new significance tests. The independent rescoring audit resides at `audit_work/original_raw_recheck_20261211/README.md`.

The input root is `current_evidence/original_late_verified/original/results/`. The original run is `research_t4/20261130T053915Z-research-4cdace5f/`. The verified source archive SHA-256 is `482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807`.

| Extract | Local original evidence |
|---|---|
| `screen_and_discovery.csv` | Each seed's screening, reliable set and evaluation records. `recovery_trajectory_analysis/accuracy_by_external_step.csv`, `paired_accuracy_gaps.csv` and `recovery_diagnostics.json` |
| `random_placement.csv` | Each seed's `rollouts.jsonl` and `recovery_trajectory_analysis/reward_assignment_opportunities.csv` |
| `strict_endpoint.csv` | `recovery_primary_analysis/primary_analysis.json` and each seed's `evaluations.jsonl` |
| `replay_predictions.csv` | Each seed's `rollouts.jsonl` and `evaluations.jsonl` |
| `exposure.csv` | `recovery_trajectory_analysis/training_exposure_by_segment.csv` summed over seed, each shared prefix counted once |
| Eligibility and implementation | `prepared_t4_recovery/qualification_analysis.json`, `prepared_t4_recovery/decision.json`, `prepared_t4_recovery/frozen/protocol.md`, `t4_real_replay_audit/manifest.json` |

For the proposal and pilot only, see `report_sources/IST597_002/Capability_Regression_Research_Freeze.txt`, lines 336–374 and 651–676, and `report_sources/IST597_002/IshanSB_CapabilityRegressionUnderSystematicVerifierErrorsInRLVR.txt`, lines 275–355. The historical pilot figure and table are background material. This check did not rescore the pilot.
