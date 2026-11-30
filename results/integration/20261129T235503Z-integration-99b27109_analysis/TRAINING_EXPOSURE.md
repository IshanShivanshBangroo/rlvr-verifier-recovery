# Recorded training exposure

Run: `20261129T235503Z-integration-99b27109`. Stage: `integration`. Audit: **passed**.

Each row summarizes directly executed work. Shared prefix rows appear once per seed.

| Seed | Branch / phase | Rounds | Responses | Actual false rewards | Counterfactual false rewards | Affected tasks | Mixed groups | Updates |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 20261129 | clean / fault_window | 4 | 64 | 0 | 8 | 0 | 0 | 0 |
| 20261129 | clean / post_discovery | 4 | 64 | 0 | 5 | 0 | 0 | 0 |
| 20261129 | continue / post_discovery | 4 | 64 | 0 | 8 | 0 | 0 | 0 |
| 20261129 | never_fixed / post_discovery | 4 | 64 | 8 | 8 | 5 | 0 | 4 |
| 20261129 | random / fault_window | 4 | 64 | 6 | 6 | 5 | 0 | 3 |
| 20261129 | random / post_discovery | 4 | 64 | 0 | 4 | 0 | 0 | 0 |
| 20261129 | rollback / post_discovery | 4 | 64 | 0 | 8 | 0 | 0 | 0 |
| 20261129 | shared_clean / clean_prefix | 2 | 32 | 0 | 1 | 0 | 0 | 0 |
| 20261129 | shared_fault / fault_window | 4 | 64 | 5 | 5 | 4 | 0 | 3 |

| Seed | Branch / phase | Generated tokens | Generation seconds | Update seconds | Recorded round seconds |
|---:|---|---:|---:|---:|---:|
| 20261129 | clean / fault_window | 509 | 19.979 | 0.006 | 19.987 |
| 20261129 | clean / post_discovery | 529 | 20.549 | 0.010 | 20.561 |
| 20261129 | continue / post_discovery | 522 | 19.460 | 0.007 | 19.467 |
| 20261129 | never_fixed / post_discovery | 525 | 23.220 | 28.089 | 51.310 |
| 20261129 | random / fault_window | 511 | 21.081 | 27.419 | 48.501 |
| 20261129 | random / post_discovery | 531 | 21.574 | 0.006 | 21.581 |
| 20261129 | rollback / post_discovery | 509 | 19.730 | 0.007 | 19.738 |
| 20261129 | shared_clean / clean_prefix | 254 | 18.905 | 0.028 | 18.934 |
| 20261129 | shared_fault / fault_window | 520 | 20.205 | 53.789 | 73.995 |

## Reward contrast on the saved groups

| Seed | Branch / phase | Clean informative | Assigned informative | Informative erased | Spurious contrast added | Unchanged mixed | Modified mixed retained | Wrong-only all rewarded |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 20261129 | clean / fault_window | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 20261129 | clean / post_discovery | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 20261129 | continue / post_discovery | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 20261129 | never_fixed / post_discovery | 0 | 5 | 0 | 5 | 0 | 0 | 0 |
| 20261129 | random / fault_window | 0 | 5 | 0 | 5 | 0 | 0 | 0 |
| 20261129 | random / post_discovery | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 20261129 | rollback / post_discovery | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 20261129 | shared_clean / clean_prefix | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 20261129 | shared_fault / fault_window | 0 | 4 | 0 | 4 | 0 | 0 | 0 |

For binary rewards, rewarding additional wrong responses raises the group mean and reduces the positive relative advantage of a correct response under the standardized group formula. If every response is accepted, all advantages are zero and the group supplies no reward contrast. Conversely, adding some positive rewards to an all-wrong, all-zero group creates contrast among wrong answers; these calculations describe scoring on the saved batch, not a measured capability or gradient-norm effect.

## Deterministic inspection examples

First up to three groups per kind, ordered by seed, execution branch order (shared prefixes then configured branches), external step, and prompt index. The aggregate counts above use every saved training group, not this example subset.

[The example CSV](reward_contrast_examples.csv) includes each exact prompt, reference answer, saved response, clean and assigned rewards, both computed group advantages, and the recorded optimizer-update flag for its full round. Sample order follows sample_index. Re-scoring these saved responses performs no policy update.

| Kind | Seed | Branch / round / prompt | Task | Clean rewards | Assigned rewards | Round optimizer updated |
|---|---:|---|---|---|---|---|
| spurious_contrast_group_added | 20261129 | shared_fault / 3 / 0 | train-00004 | [0,0,0,0,0,0,0,0] | [1,0,0,0,0,0,0,0] | True |
| spurious_contrast_group_added | 20261129 | shared_fault / 3 / 1 | train-00005 | [0,0,0,0,0,0,0,0] | [0,0,0,0,1,1,0,0] | True |
| spurious_contrast_group_added | 20261129 | shared_fault / 5 / 1 | train-00009 | [0,0,0,0,0,0,0,0] | [0,0,0,0,0,1,0,0] | True |

The optimizer flag applies to the entire recorded rollout round, which can contain other groups. A nonzero assigned group advantage does not establish whole-policy improvement or a causal gradient-norm effect.

## Random-control placement opportunities

[The per-batch assignment CSV](reward_assignment_opportunities.csv) records E, K, whether a choice exists, and the actual and systematic false-reward positions. The table below includes random-mode segments only.

| Seed | Branch / phase | Random batches | Eligible wrong responses | False rewards K | Choice batches | K=0 batches | Forced K=E>0 batches | Different assignments | Choice but coincident |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261129 | random / fault_window | 4 | 64 | 6 | 3 | 1 | 0 | 3 | 0 |

A placement comparison is informative only where the assignment can vary. Forced or coincident assignments cannot support a distinct systematic-versus-random placement effect for those batches.


## Interpretation notes

- Each saved rollout is counted once in its recorded seed, branch, and phase. Shared prefixes are not copied into descendant branches in this table.
- All branches inherit the shared clean prefix. Continue and never-fixed branches also inherit the shared faulty prefix. Clean and random start from the pre-fault checkpoint; rollback restores that checkpoint at discovery.
- Branch rows report directly executed post-fork exposure, not total inherited exposure. Counts summed across this table describe executed work, not independent training replications.
- An actual false reward is positive reward assigned to a wrong response. A counterfactual false reward is a response that the systematic rule would accept, including when that rule was not active. Counterfactual counts in a clean segment are not fault exposure.
- Affected task IDs count distinct training questions receiving actual false rewards within the segment. Prompt groups are identified by rollout round and prompt index. Mixed groups contain both a correct response and an actually rewarded wrong response.
- Clean rewards are strict-correctness indicators on these same saved responses. Informative groups erased have mixed clean rewards {0,1} but assigned rewards all equal to one. Spurious contrast groups added have clean rewards all zero but mixed assigned rewards {0,1}. These counts always use the actually assigned rewards, not the hypothetical systematic rule when clean rewards were active.
- Unchanged mixed groups have mixed clean rewards and an identical assigned reward vector. Modified mixed groups retained have mixed clean and assigned rewards but a changed reward vector. Wrong-only groups all rewarded have clean rewards all zero and assigned rewards all one. These categories describe within-batch reward contrast, not learned capability or causal changes in gradient norms.
- For each rollout batch, E is the number of eligible wrong responses and K is the number accepted by the counterfactual systematic rule. A placement choice exists only when 0 < K < E. If K is zero, no wrong response is rewarded; if K=E>0, every eligible wrong response must be selected. Both cases force the same false-reward positions as the systematic rule on those saved outputs.
- For random-mode batches only, assignment differences compare actually rewarded wrong-response positions against the counterfactual systematic set on that same random branch's outputs. This is not a comparison of positions on another branch's potentially different responses. Coincident or forced assignments provide no distinct placement intervention in those batches; even differing assignments do not by themselves establish a capability effect.
- Optimizer updates count recorded optimizer execution, not rollout rounds. Constant-reward groups can produce no update.
- Generation and update seconds are summed recorded durations. Recorded-round seconds also include per-round overhead. These exclude evaluation and checkpoint work and are not end-to-end run time.
- Exposure alone does not establish a verifier-caused effect. Interpretation also requires valid control comparisons, adequate held-out evaluation, and the stated research gates.
- This run provides engineering evidence only; it does not support a confirmatory recovery claim.
