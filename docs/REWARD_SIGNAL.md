# What a false reward changes in a response group

The training objective uses the reward differences within each group of generated responses. A false positive can therefore change the learning signal even when every genuinely correct response keeps its reward. This note states an algebraic property of that objective and explains how to inspect it in the saved model records. It is not a claim of a new theorem or of measured capability loss.

For group rewards \(r_1,\ldots,r_G\), the implemented advantage is

\[
A_i=\frac{r_i-\bar r}{s_r+10^{-4}},
\]

where \(s_r\) is the sample standard deviation. If the assigned rewards are all equal, every numerator is zero and every advantage is zero. Adding the stabilizing constant does not change this result. That group contributes no current reward contrast to the loss.

Consider four saved responses where the reference evaluator gives rewards \([0,1,0,0]\). If the three wrong answers satisfy the numerical fault, the faulty rewards become \([1,1,1,1]\). The clean advantages are approximately \([-0.4999,1.4997,-0.4999,-0.4999]\), while the faulty advantages are exactly zero. The increase in accepted reward has removed the distinction between the correct and wrong responses.

This situation occurs in the actual Qwen development run. In seed 20261201, rounds 12 and 13 contain affected prompt groups `train-00022` and `train-00025`. Each round's other group also has constant rewards, so the implementation skips the entire optimizer and scheduler step. The skipped update is recorded directly. These examples are identified by seed, round and prompt, and the analysis retains their complete generated text and both reward vectors in `reward_contrast_examples.csv`.

A constant group alone does not imply that the whole batch skips its update. Other groups may still contribute a nonzero signal. Also, zero current gradient would not generally prevent an optimizer with momentum or weight decay from moving parameters. This runner explicitly skips the optimizer and scheduler when all group advantages are zero. The distinction matters when reproducing the result in another training system.

The analysis separates three cases:

| Case | Reference rewards | Assigned rewards | Interpretation |
| --- | --- | --- | --- |
| Erased contrast | At least two values | All equal | A reference distinction disappears. |
| Added contrast | All equal | At least two values | The verifier creates a distinction absent from reference correctness. |
| Retained contrast | At least two values | At least two values | A distinction remains, but its direction or magnitude may change. |

These are properties of observed rewards on a fixed group of outputs. They do not determine the effect of the corresponding parameter update on unseen problems. Held-out, paired comparisons against the clean branch are needed to measure that effect.

## When the random control has no alternative

Let \(E\) be the number of eligible wrong responses in a batch and \(K\) the number selected for false rewards. A count-matched random control has \(\binom{E}{K}\) possible subsets. If \(K=0\) or \(K=E\), there is only one subset, so random placement must coincide with the systematic placement on that batch. Choices exist only when \(0<K<E\).

The audit records both whether an alternative placement was possible and whether the realized random assignment actually differed. It reports these counts per seed. A completed random branch without any differing assignments is an execution check, but it cannot establish a contrast between systematic and random placement. This limitation does not disappear by increasing the number of repeated evaluations of that same branch.

These diagnostics are part of the development findings. A later study should choose its task and sampling settings using separate development data, record the resulting exposure and placement opportunities, and then freeze the comparison before evaluating new test problems.
