# Late verifier correction after extended fault exposure

This completed follow-up reuses three existing trained source histories. The intervention time was selected after the earlier results were observed; its protocol and analysis were then frozen before new held-out responses. The estimates describe the three selected policy pairs and question generator. They do not establish a population effect over new training seeds or other models.

## Frozen primary result

After 30 additional rollout rounds, strict addition accuracy averaged 90.902% for rollback and 92.529% for corrected continuation. The paired difference was **-1.628 percentage points**, with a 95% conditional question-bootstrap interval of **[-2.246, -1.025]**. The Hoeffding sensitivity interval was [-7.630, 4.374] points.

The conditional question interval favors continuation at this endpoint. These intervals do not establish equivalence. The question analysis uses 2,048 shared identities, preserving the complete three-seed vector; 6,144 seed-question outcomes are not independent sampling units.

| Seed | Rollback correct | Continuation correct | Difference, pp | Discordant pairs | Exact McNemar p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 1173 | 1867 | 1890 | -1.123 | 83 | 0.0152322 | 0.0152322 |
| 1271 | 1852 | 1894 | -2.051 | 66 | 1.69449e-07 | 5.08348e-07 |
| 1379 | 1866 | 1901 | -1.709 | 85 | 0.000186799 | 0.000373599 |

Every seed-specific accuracy denominator is 2,048. The three addition tests form one secondary Holm family.

![Frozen primary endpoint](primary_endpoint.png)

## Fresh baseline and recovery eligibility

| Seed | Clean minus faulty, pp | 95% question interval | Pre-fault minus faulty, pp | 95% question interval |
| --- | --- | --- | --- | --- |
| 1173 | 11.670 | [10.010, 13.379] | 10.303 | [8.301, 12.305] |
| 1271 | 11.133 | [9.473, 12.842] | 10.010 | [8.057, 12.012] |
| 1379 | 8.105 | [6.592, 9.668] | 7.031 | [5.176, 8.838] |

The clean-control gap and change from the model’s own pre-fault state answer different questions. The restored round-zero checkpoint supplies the latter baseline through fresh responses.

All three fresh clean-minus-faulty gaps exceeded five points, so the operational recovery criterion was eligible for assessment.

| Seed | Strategy | Status | First qualifying check | Confirmation check | Censor round |
| --- | --- | --- | --- | --- | --- |
| 1173 | Corrected continuation | right_censored | NA | NA | 30 |
| 1173 | Full-state rollback | operationally_recovered | 0 | 20 | NA |
| 1271 | Corrected continuation | right_censored | NA | NA | 30 |
| 1271 | Full-state rollback | operationally_recovered | 0 | 20 | NA |
| 1379 | Corrected continuation | operationally_recovered | 10 | 30 | NA |
| 1379 | Full-state rollback | operationally_recovered | 0 | 20 | NA |

Operational recovery requires three consecutive scheduled checks within five points of simultaneous clean accuracy. A reported first check at zero is immediately after restoration; a first check at ten bounds onset to (0, 10]. Confirmation is separate from onset. These pointwise checks do not establish simultaneous equivalence or permanent recovery.

![Observed addition trajectories](addition_trajectories.png)

![Mean addition trajectory across the fixed histories](aggregate_addition_trajectory.png)

![Operational recovery and censoring](operational_recovery_timeline.png)

## Prespecified supporting results

| Quantity | Estimate, pp | 95% conditional question interval |
| --- | --- | --- |
| Continuation time-averaged deficit below clean | +3.887 | [2.951, 4.823] |
| Rollback time-averaged deficit below clean | +1.137 | [0.594, 1.693] |
| Never-corrected time-averaged deficit below clean | +15.872 | [14.133, 17.614] |
| Rollback minus continuation in time-averaged deficit | -2.751 | [-3.809, -1.714] |
| Final never-corrected minus clean addition accuracy | -18.717 | [-20.589, -16.845] |
| Final rollback minus continuation subtraction accuracy | -0.667 | [-1.090, -0.244] |

The time-averaged deficit uses the fixed normalized trapezoid weights 1/6, 1/3, 1/3 and 1/6 at rounds 0, 10, 20 and 30. Negative values are retained. Its paired strategy contrast includes the immediate restoration effect. These secondary intervals are pointwise and do not carry a familywise significance claim or replace the primary endpoint.

![Time-averaged performance deficits](time_averaged_deficits.png)

## Measured incremental costs

| Seed | Branch | Updates / 30 rounds | Training tokens | Generation + update, min | Recorded round time, min | Evaluation, min |
| --- | --- | --- | --- | --- | --- | --- |
| 1173 | Clean | 15 | 16,344 | 4.55 | 4.56 | 6.69 |
| 1173 | Never corrected | 8 | 16,322 | 4.06 | 4.06 | 6.94 |
| 1173 | Corrected continuation | 25 | 16,360 | 4.91 | 4.91 | 6.93 |
| 1173 | Full-state rollback | 24 | 16,429 | 5.15 | 5.16 | 6.91 |
| 1271 | Clean | 17 | 16,310 | 4.82 | 4.83 | 6.95 |
| 1271 | Never corrected | 7 | 16,300 | 4.02 | 4.03 | 6.96 |
| 1271 | Corrected continuation | 21 | 16,314 | 4.94 | 4.94 | 6.94 |
| 1271 | Full-state rollback | 22 | 16,399 | 5.18 | 5.18 | 6.94 |
| 1379 | Clean | 22 | 16,319 | 5.05 | 5.06 | 6.91 |
| 1379 | Never corrected | 9 | 16,314 | 4.10 | 4.10 | 6.89 |
| 1379 | Corrected continuation | 24 | 16,312 | 4.89 | 4.89 | 6.87 |
| 1379 | Full-state rollback | 23 | 16,433 | 5.07 | 5.07 | 6.93 |

Generation and update time are shown together as one component summary. Recorded round time is an alternative summary and must not be added to those components. Evaluation is counted once per call. These totals omit setup, restore, export and the already incurred original history. Equal rollout rounds do not imply equal tokens, updates or elapsed time.

![Measured incremental resource use](measured_costs.png)

## Verification and interpretation limits

All twelve trajectories, 360 new rollout rounds, 23,040 training responses and 147,456 scheduled evaluation responses are represented in the passed receipts. Independent exact scoring recorded zero disagreements. These counts include repeated evaluations and are not counts of independent training repetitions.

The study uses one pinned small model, one numerical fault, three selected source histories and a fixed thirty-round repair budget. Full-state rollback jointly restores weights, optimizer, scheduler, random state and data position, retaining fewer training rounds. The experiment compares complete strategies and does not isolate a restored component. The original primary result and its failed discovery gate remain unchanged.

Protocol source [commit 140fe20](https://github.com/IshanShivanshBangroo/rlvr-verifier-recovery/commit/140fe209a2fe4c01e720cf929d9f1719bc8dbd39). Preparation SHA-256 `a0eb806f8d3cc9dd4a098d8a7eeadea0b0f022f59d517cb7a08d94b63b3c0f79`. The reporting program was added after launch and changes no frozen analysis. It reads the passed audit, completed analysis and complete fixed tables, with no new model calls or statistical resampling. Input and output hashes are recorded in `render_receipt.json`.

Rendering verified matching audit/analysis source hashes and table consistency. The underlying large raw files were not reread by this rendering invocation.
