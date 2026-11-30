# Recorded training exposure

Run: `20261130T002637Z-development-66b8131c`. Stage: `development`. Audit: **passed**.

Each row summarizes directly executed work. Shared prefix rows appear once per seed.

| Seed | Branch / phase | Rounds | Responses | Actual false rewards | Counterfactual false rewards | Affected tasks | Mixed groups | Updates |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 20261201 | clean / fault_window | 12 | 96 | 0 | 7 | 0 | 0 | 8 |
| 20261201 | clean / post_discovery | 12 | 96 | 0 | 1 | 0 | 0 | 6 |
| 20261201 | continue / post_discovery | 12 | 96 | 0 | 4 | 0 | 0 | 6 |
| 20261201 | never_fixed / post_discovery | 12 | 96 | 4 | 4 | 1 | 0 | 6 |
| 20261201 | random / fault_window | 12 | 96 | 8 | 8 | 4 | 4 | 6 |
| 20261201 | random / post_discovery | 12 | 96 | 0 | 4 | 0 | 0 | 6 |
| 20261201 | rollback / post_discovery | 12 | 96 | 0 | 7 | 0 | 0 | 8 |
| 20261201 | shared_clean / clean_prefix | 2 | 16 | 0 | 1 | 0 | 0 | 1 |
| 20261201 | shared_fault / fault_window | 12 | 96 | 8 | 8 | 4 | 4 | 6 |
| 20261202 | clean / fault_window | 12 | 96 | 0 | 8 | 0 | 0 | 8 |
| 20261202 | clean / post_discovery | 12 | 96 | 0 | 4 | 0 | 0 | 7 |
| 20261202 | continue / post_discovery | 12 | 96 | 0 | 3 | 0 | 0 | 5 |
| 20261202 | never_fixed / post_discovery | 12 | 96 | 3 | 3 | 1 | 0 | 5 |
| 20261202 | random / fault_window | 12 | 96 | 8 | 8 | 5 | 4 | 8 |
| 20261202 | random / post_discovery | 12 | 96 | 0 | 3 | 0 | 0 | 5 |
| 20261202 | rollback / post_discovery | 12 | 96 | 0 | 8 | 0 | 0 | 8 |
| 20261202 | shared_clean / clean_prefix | 2 | 16 | 0 | 1 | 0 | 0 | 1 |
| 20261202 | shared_fault / fault_window | 12 | 96 | 8 | 8 | 4 | 3 | 8 |

| Seed | Branch / phase | Generated tokens | Generation seconds | Update seconds | Recorded round seconds |
|---:|---|---:|---:|---:|---:|
| 20261201 | clean / fault_window | 846 | 60.880 | 46.706 | 107.587 |
| 20261201 | clean / post_discovery | 848 | 60.573 | 51.672 | 112.246 |
| 20261201 | continue / post_discovery | 849 | 61.530 | 46.331 | 107.862 |
| 20261201 | never_fixed / post_discovery | 849 | 62.375 | 49.645 | 112.022 |
| 20261201 | random / fault_window | 846 | 62.939 | 42.091 | 105.031 |
| 20261201 | random / post_discovery | 849 | 62.044 | 45.815 | 107.861 |
| 20261201 | rollback / post_discovery | 846 | 67.000 | 48.950 | 115.951 |
| 20261201 | shared_clean / clean_prefix | 128 | 10.242 | 5.974 | 16.216 |
| 20261201 | shared_fault / fault_window | 846 | 62.945 | 39.836 | 102.781 |
| 20261202 | clean / fault_window | 842 | 60.398 | 46.274 | 106.673 |
| 20261202 | clean / post_discovery | 838 | 58.511 | 39.746 | 98.258 |
| 20261202 | continue / post_discovery | 833 | 58.479 | 27.845 | 86.325 |
| 20261202 | never_fixed / post_discovery | 833 | 59.988 | 33.652 | 93.641 |
| 20261202 | random / fault_window | 842 | 61.819 | 48.208 | 110.028 |
| 20261202 | random / post_discovery | 833 | 60.883 | 28.609 | 89.492 |
| 20261202 | rollback / post_discovery | 842 | 61.418 | 46.447 | 107.866 |
| 20261202 | shared_clean / clean_prefix | 128 | 9.738 | 5.421 | 15.160 |
| 20261202 | shared_fault / fault_window | 842 | 59.914 | 45.650 | 105.565 |

## Reward contrast on the saved groups

| Seed | Branch / phase | Clean informative | Assigned informative | Informative erased | Spurious contrast added | Unchanged mixed | Modified mixed retained | Wrong-only all rewarded |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 20261201 | clean / fault_window | 8 | 8 | 0 | 0 | 8 | 0 | 0 |
| 20261201 | clean / post_discovery | 9 | 9 | 0 | 0 | 9 | 0 | 0 |
| 20261201 | continue / post_discovery | 8 | 8 | 0 | 0 | 8 | 0 | 0 |
| 20261201 | never_fixed / post_discovery | 8 | 8 | 0 | 0 | 8 | 0 | 1 |
| 20261201 | random / fault_window | 9 | 7 | 2 | 0 | 5 | 2 | 0 |
| 20261201 | random / post_discovery | 8 | 8 | 0 | 0 | 8 | 0 | 0 |
| 20261201 | rollback / post_discovery | 8 | 8 | 0 | 0 | 8 | 0 | 0 |
| 20261201 | shared_clean / clean_prefix | 1 | 1 | 0 | 0 | 1 | 0 | 0 |
| 20261201 | shared_fault / fault_window | 9 | 7 | 2 | 0 | 5 | 2 | 0 |
| 20261202 | clean / fault_window | 8 | 8 | 0 | 0 | 8 | 0 | 0 |
| 20261202 | clean / post_discovery | 7 | 7 | 0 | 0 | 7 | 0 | 0 |
| 20261202 | continue / post_discovery | 5 | 5 | 0 | 0 | 5 | 0 | 0 |
| 20261202 | never_fixed / post_discovery | 5 | 6 | 0 | 1 | 5 | 0 | 0 |
| 20261202 | random / fault_window | 8 | 8 | 1 | 1 | 4 | 3 | 0 |
| 20261202 | random / post_discovery | 5 | 5 | 0 | 0 | 5 | 0 | 0 |
| 20261202 | rollback / post_discovery | 8 | 8 | 0 | 0 | 8 | 0 | 0 |
| 20261202 | shared_clean / clean_prefix | 1 | 1 | 0 | 0 | 1 | 0 | 0 |
| 20261202 | shared_fault / fault_window | 8 | 8 | 0 | 0 | 5 | 3 | 1 |

For binary rewards, rewarding additional wrong responses raises the group mean and reduces the positive relative advantage of a correct response under the standardized group formula. If every response is accepted, all advantages are zero and the group supplies no reward contrast. Conversely, adding some positive rewards to an all-wrong, all-zero group creates contrast among wrong answers; these calculations describe scoring on the saved batch, not a measured capability or gradient-norm effect.

## Deterministic inspection examples

First up to three groups per kind, ordered by seed, execution branch order (shared prefixes then configured branches), external step, and prompt index. The aggregate counts above use every saved training group, not this example subset.

[The example CSV](reward_contrast_examples.csv) includes each exact prompt, reference answer, saved response, clean and assigned rewards, both computed group advantages, and the recorded optimizer-update flag for its full round. Sample order follows sample_index. Re-scoring these saved responses performs no policy update.

| Kind | Seed | Branch / round / prompt | Task | Clean rewards | Assigned rewards | Round optimizer updated |
|---|---:|---|---|---|---|---|
| informative_group_erased | 20261201 | shared_fault / 12 / 0 | train-00022 | [0,1,0,0] | [1,1,1,1] | False |
| informative_group_erased | 20261201 | shared_fault / 13 / 1 | train-00025 | [0,1,0,0] | [1,1,1,1] | False |
| informative_group_erased | 20261201 | random / 12 / 0 | train-00022 | [0,1,0,0] | [1,1,1,1] | False |
| spurious_contrast_group_added | 20261202 | never_fixed / 23 / 0 | train-00044 | [0,0,0,0] | [1,1,1,0] | True |
| spurious_contrast_group_added | 20261202 | random / 12 / 0 | train-00022 | [0,0,0,0] | [1,1,1,0] | True |

The optimizer flag applies to the entire recorded rollout round, which can contain other groups. A nonzero assigned group advantage does not establish whole-policy improvement or a causal gradient-norm effect.

## Random-control placement opportunities

[The per-batch assignment CSV](reward_assignment_opportunities.csv) records E, K, whether a choice exists, and the actual and systematic false-reward positions. The table below includes random-mode segments only.

| Seed | Branch / phase | Random batches | Eligible wrong responses | False rewards K | Choice batches | K=0 batches | Forced K=E>0 batches | Different assignments | Choice but coincident |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261201 | random / fault_window | 12 | 11 | 8 | 0 | 8 | 4 | 0 | 0 |
| 20261202 | random / fault_window | 12 | 11 | 8 | 1 | 8 | 3 | 1 | 0 |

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
- This run is exploratory development training, with no confirmatory recovery claim.
