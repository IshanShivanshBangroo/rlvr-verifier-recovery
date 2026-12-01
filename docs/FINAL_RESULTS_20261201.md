# Completed research results, 1 December 2026

The frozen study `20261130T053915Z-research-4cdace5f` completed at 03:29:04 Eastern on 1 December 2026. All three seeds, all fifteen seed-branch combinations and all thirty seed-branch-task endpoints are present. Every endpoint contains 2,048 questions, yielding 61,440 endpoint responses. No seed, branch or planned endpoint was removed because of its result.

The [full paper](../paper/RLVR_Verifier_Study.md) combines this study with the separately identified development and inference evidence. The [completed-run report](../results/completed_research_20261201/report/COMPLETED_STUDY_REPORT.md) provides the frozen study's methods, tables and figures. The [current paper scope](FINAL_PAPER_SCOPE_20261201.md) states the boundaries of the combined evidence. This completion record supersedes earlier pending-run descriptions while preserving their dated files.

## Primary endpoint

The frozen primary contrast is strict addition accuracy for complete-state rollback minus corrected continuation at external round 65, following thirty post-discovery rollout rounds. The analysis weights seeds 1173, 1271 and 1379 equally.

| Quantity | Completed value |
| --- | --- |
| Rollback correct answers | 5,619/6,144, or 91.455078125% |
| Corrected continuation correct answers | 5,610/6,144, or 91.30859375% |
| Difference | +0.146484375 percentage points |
| Conditional paired-question bootstrap 95% interval | [-0.4557291667, 0.7486979167] percentage points |
| Hoeffding 95% sensitivity interval | [-5.8555330707, 6.1485018207] percentage points |
| Unclipped Hoeffding half-width | 6.0020174457 percentage points |
| Bootstrap | 19,999 resamples, PCG64 seed 87103265, linear quantiles |

The sampling unit is a shared question identity with its complete three-seed outcome vector. There are 2,048 sampling units, rather than 6,144 independent seed-question observations. Both intervals concern question sampling conditional on the three fixed trained policy pairs. Neither estimates a training-seed population effect. Both intervals include zero; superiority and equivalence are not established.

| Seed | Rollback correct / 2,048 | Continuation correct / 2,048 | Difference in percentage points | Holm-adjusted addition p |
| --- | --- | --- | --- | --- |
| 1173 | 1,868 | 1,874 | -0.29296875 | 1.0 |
| 1271 | 1,873 | 1,865 | +0.390625 | 1.0 |
| 1379 | 1,878 | 1,871 | +0.341796875 | 1.0 |

The Holm family contains exactly the three prespecified seed-specific addition tests. Subtraction, screening, other endpoint contrasts and trajectory intervals are exploratory. Exact values are in [primary_analysis.json](../results/completed_research_20261201/frozen_analyses/primary/primary_analysis.json), [primary_endpoint.csv](../results/completed_research_20261201/report/primary_endpoint.csv) and [per_seed_paired_tests.csv](../results/completed_research_20261201/report/per_seed_paired_tests.csv).

## Discovery and recovery-time eligibility

| Seed | Clean minus faulty at discovery in percentage points | Deficit above 5 points | Random assignments replayed | Informative random-control diagnostic |
| --- | --- | --- | --- | --- |
| 1173 | 2.197265625 | No | 30/30, passed | Failed, 7 choice batches; 8 required |
| 1271 | 1.171875 | No | 30/30, passed | Passed, 11 choice batches |
| 1379 | 1.708984375 | No | 30/30, passed | Passed, 10 choice batches |

None of the three seeds met the required discovery deficit. All six continuation/rollback recovery-time records therefore remain `not_assessed`, with no onset interval or confirmation time assigned. This is a scientific limitation of the completed experiment. It is neither missing execution nor a censored recovery failure. The frozen operational rule requires accuracy no more than five points below the paired clean branch at three consecutive scheduled checks, conditional on discovery and baseline eligibility.

The fixed-endpoint comparison remains reportable. It does not establish that a sufficiently large initial capability deficit occurred or that either strategy recovered from such a deficit. A clean-control gap and a decline from the pre-fault checkpoint are distinct measurements. The report retains both.

Seed 1173's random-control diagnostic failure remains visible. Its saved random assignments replay correctly, but replay correctness does not make a control scientifically informative. Diagnostic outcomes never exclude a seed or suppress its endpoint. See [recovery_diagnostics.csv](../results/completed_research_20261201/report/recovery_diagnostics.csv), [fault_and_random_exposure.csv](../results/completed_research_20261201/report/fault_and_random_exposure.csv) and [finalization_summary.json](../results/completed_research_20261201/supplement/finalization_summary.json).

## Execution and integrity evidence

| Check | Recorded outcome |
| --- | --- |
| Planned branches and endpoints | 15 completed branches and 30 complete endpoints |
| Trajectory inventory, schedule, coverage and duplicate checks | All 24 passed |
| Independent scoring audit | 440,805 records checked, zero errors |
| Scoring-audit composition | 390,693 evaluation, 47,040 training and 3,072 screening records |
| Complete-state replay | Passed for all 3 seeds with core-state equality |
| Random-assignment replay | Passed for all 3 seeds, 30 batches reconstructed per seed |
| Supplemental audit | Passed, with scientific diagnostic outcomes retained separately |
| Analysis package manifest | All 62 listed files match byte lengths and SHA-256 hashes |
| Reporting inputs | Before/after inventories are byte-identical |
| Report receipt | Completion, required audits and successful PDF creation recorded |

The 61,440 endpoint responses are a subset of the evaluation total and must not be added to the 440,805 audit total. The completed analysis archive is 1,890,616 bytes with SHA-256 `7899ee8d0ec7beff0415cc472ce133952ec7b5481db9d4b0a8e5e2dcd752f759`.

The final package review checked saved hashes, tables, counts and recorded audit results. It did not repeat model inference or directly inspect the separate raw-evidence archive. The supporting records are [MANIFEST.json](../results/completed_research_20261201/MANIFEST.json), [trajectory audit](../results/completed_research_20261201/frozen_analyses/trajectory/audit.json), [replay records](../results/completed_research_20261201/replay/), [supplemental audit](../results/completed_research_20261201/supplement/FINALIZATION_AUDIT.md), [report receipt](../results/completed_research_20261201/report/report_receipt.json) and [raw-evidence reference](../results/completed_research_20261201/RAW_EVIDENCE_REFERENCE.json).

## Interpretation and completed scope

The research training evidence concerns one Qwen2.5-0.5B-Instruct revision, one systematic numerical fault, synthetic decimal arithmetic, three fixed seeds and a thirty-round post-discovery budget. The two earlier T4 development seeds are reported as development evidence. The sixteen-implementation comparison is an inference study with no policy updates; it does not extend the training result to sixteen models or sixteen independent families.

Complete-state replay is a reproducibility result. Rollback at external round 65 reproduced the corresponding clean round-35 scientific state, including model, optimizer, scheduler, random state, data cursor and update step. It does not demonstrate an accuracy benefit. Rollback changes these components jointly and retains fewer clean rounds than the clean control at external round 65.

Both repair strategies incurred the faulty window before their thirty new rollout rounds. Discarding a faulty state does not erase its computation. Equal rounds do not establish equal tokens, updates, wall time or monetary cost. The [post-discovery cost table](../results/completed_research_20261201/report/post_discovery_costs.csv) and [direct-segment cost table](../results/completed_research_20261201/report/direct_segment_costs.csv) retain those measured differences.

The completed evidence supports reporting the fixed-policy endpoint, unsuccessful recovery-time eligibility, diagnostic limitations and reproducibility findings. It does not establish broad capability loss, a causal mechanism, permanent non-recovery, superiority, equivalence, publication acceptance or a particular course grade. No further execution is needed to state these results accurately.
