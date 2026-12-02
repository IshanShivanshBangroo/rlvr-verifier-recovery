# Final evidence and research-gap review

Review date 1 December 2026, Eastern time

## Judgment

The project has concrete, reproducible numerical results and a bounded empirical contribution suitable for the documented research-oriented course scope. It does not yet establish a general repair rule, a causal mechanism, or strong main-track publication readiness. This review adds no model calls or experimental observations and does not alter frozen analyses.

The instructor requirement is to explain the existing research, the unresolved problem, the contribution and intended beneficiaries. Passing audits alone does not satisfy that requirement.

## Numerical verification

A fresh table-level check independently recomputed counts, rates, the discovery gates, sustained-recovery classifications, normalized trajectory deficits and the secondary paired tests. All 72 count rows are internally consistent.

| Quantity | Verified result |
| --- | --- |
| Final addition, corrected continuation | 5685/6144 = 92.529296875% |
| Final addition, full-state rollback | 5585/6144 = 90.9016927083% |
| Continuation advantage in histories 1173, 1271, 1379 | 1.123046875, 2.05078125, 1.708984375 percentage points |
| Aggregate rollback minus continuation | -1.6276041667 points |
| Conditional question-bootstrap 95% interval | [-2.24609375, -1.025390625] points |
| Prespecified Hoeffding sensitivity interval | [-7.6296216124, +4.3744132791] points |
| Average deficit relative to clean | Rollback 1.1366102431; continuation 3.8872612847 points |
| Fresh-question declines from each own pre-fault policy | 10.302734375, 10.009765625, 7.03125 points |
| Original endpoint comparison | +0.146484375 points for rollback; interval [-0.4557291667, +0.7486979167] |

The original result remains inconclusive, with recovery unassessed because its gate failed. It is not replaced by the late follow-up.

Rollback qualifies at post-restoration round 0 and is confirmed at 20 in all three histories. Continuation qualifies at 10 and confirms at 30 in one history. The other two qualify at rounds 20 and 30 but lack a third check within the budget, so they are right-censored rather than permanently unrecovered. Every repair branch meets the five-point threshold at the final check.

The earlier raw reanalysis reproduced all seven CSV tables and both analysis/audit receipts byte for byte. Independent rescoring covered 147,456 evaluation plus 23,040 training records, with zero scoring disagreements. All 13 default notebook code cells passed. These checks establish consistency of the saved evidence, not independent replication of training.

Every addition observation has valid formatting and no truncation. Two format failures occur in the subtraction baseline records for the identical continuation/never-corrected state of history 1271. They do not account for the primary addition difference. The scoring audit checks saved response and finish metadata; it does not independently decode every token or prove each optimizer update.

## Novelty boundary after a stricter prior-work check

| Primary source | Established overlap | Boundary for this project |
| --- | --- | --- |
| [Egashira et al.](https://files.sri.inf.ethz.ch/website/papers/egashira2026delay.pdf) | Systematic numerical verifier errors can damage training. | Fault-induced arithmetic degradation is supporting replication evidence. |
| [Lu et al., section 6.3](https://arxiv.org/html/2611.32037v1) | Environment repair includes rescue from an already corrupted checkpoint. | Post-corruption recovery is already studied. |
| [Thornley, Moya and Lin, Appendix D.3.2](https://www.elliott-thornley.com/src/writing/verifier-errors-rlvr/) | Projected audit correction reaches high correctness earlier but has lower final correctness than raw audit correction in one reported setting. | The generic distinction between earlier improvement and final performance is not itself new. |
| [AutoNPO, Appendix C](https://arxiv.org/html/2604.20733v2) | Restores an earlier checkpoint and replays training with later-policy guidance. | Rollback within RLVR is already an established intervention; the objective differs from verifier repair. |
| [Maco-RL, Appendix G](https://arxiv.org/html/2611.34703v1) | Reports successive reward repairs and restarts from earlier checkpoints after collapse. | Supports practical relevance, but the inspected account does not isolate continuation versus restoration. |

The narrow search did not identify the exact controlled comparison of permanent verifier correction plus continuation against complete restoration of the last clean training state. This is not an exhaustive priority claim.

The defensible contribution is evidence about that specific state-retention decision under a fixed additional-round budget, with separately declared endpoint and recovery measures. It concerns three selected histories of one small model under one numerical false-positive fault. The generic existence of an early-versus-final tradeoff, rollback itself, and verifier-induced damage must not be presented as inventions of this project.

## Strongest limitations

Rollback restores a known competent policy, and its immediate score contributes to the average deficit. Part of its apparent recovery advantage is therefore expected from the intervention. It retains 35 rounds of training at the endpoint, while continuation retains 95, including the corrupted period. Both receive 30 additional rollout rounds. Weights, optimizer, scheduler, random state and data position are restored together, changing later exposure as well. This is a comparison of complete operational strategies, not a component ablation.

Fresh held-out questions do not create fresh training histories. The bootstrap describes question uncertainty conditional on the three histories. The wider Hoeffding interval crosses zero. Equal additional rounds do not establish equal tokens, updates, wall time or total cost.

The beneficiary is a training team deciding which checkpoint to resume after finding faulty reward feedback. Intermediate accuracy matters only if intermediate policies are used or another explicit objective values recovery along the trajectory. If only the final checkpoint is used, endpoint accuracy and total cost may be the relevant decision measures. No deployment benefit was measured.

The completed numerical experiment does not answer the earlier proposed semantic method-rejection or method-choice-versus-execution questions.

## Reporting implications

Lead with the primary endpoint favoring continuation, followed by the secondary recovery and deficit results. Preserve the original inconclusive result, the selected-history scope, both uncertainty methods, and the meaning of post-restoration round 0.

The latest paper and poster review found no numerical inconsistency. Remaining improvements include the abstract's sensitivity caveat, explicit conditional uncertainty for the poster's secondary metric, an accessible artifact address, clearer recovery wording, and greater presentation time for the central finding. A final video incorporating the follow-up and actual submission remain unverified.

A stronger publication requires new evidence about when or why the strategy ranking changes. More questions or audit records alone cannot provide that evidence.

