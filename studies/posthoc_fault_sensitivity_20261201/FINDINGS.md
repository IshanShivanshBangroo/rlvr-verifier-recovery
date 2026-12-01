# Completed post-hoc numerical-rule sensitivity

All 1,280 saved main-study outputs were evaluated under fifteen combinations of numerical direction and width. The analysis made no model calls or training updates. The original 10% underestimate rule and all frozen main inputs remain unchanged.

| Relative-error width | Underestimate events | Overestimate events | Symmetric events |
|---|---:|---:|---:|
| 1% | 13 | 5 | 18 |
| 2.5% | 13 | 5 | 18 |
| 5% | 15 | 6 | 21 |
| 10% | 18 | 6 | 24 |
| 20% | 18 | 6 | 24 |

These are descriptive event counts within 1,280 saved outputs. They are not estimates from 1,280 independent model-population samples. A symmetric rule accepts both sides of the reference and therefore has twice the numerical interval width of a one-sided rule with the same listed width.

The same four implementations produce underestimate false credit at every examined width. At 1%, the counts are nine for local Qwen2.5-0.5B-Instruct, two for Mistral Small 3.1, and one each for Qwen2.5 Coder 32B and Llama 4 Scout. At the original 10% width, they are thirteen, three, one, and one. All overestimate events within the examined widths come from the local model. Increasing the width from 10% to 20% adds no events in this saved sample.

This result shows that the presence of observed underestimate false credit in those four implementations is not confined to a 10% boundary. Its measured frequency does depend on the rule. It does not establish similar training behavior under the alternate rules, a general ranking of model families, or absence of susceptibility in the other twelve implementations. The eligibility rule retains their observed formatting and output-budget limitations.

Only four implementations had any incorrect outputs eligible for the strict faulty rule. Their false-credit fractions among eligible wrong outputs were 13/31 for local Qwen (41.94%), 3/4 for Mistral Small (75%), and 1/1 each for Qwen2.5 Coder and Llama 4 Scout (100%). These are small descriptive denominators, not estimates of stable model susceptibility. The other twelve implementations had zero eligible wrong outputs, so the corresponding conditional fraction is undefined and recorded as `NA`, not zero. `eligibility_denominators.csv` reports all sixteen implementations, strict successes, format counts, cap hits, and these denominators.

The independent Decimal parser reproduced all 6,400 comparisons of format, eligibility, numeric correctness, strict correctness, and original false credit, with zero disagreements. References were reconstructed from integer-cent operands. A separate Fraction calculation using the archived parsed values reproduced all 240 implementation-by-rule summary rows. All width sequences are monotone, and the symmetric count equals the sum of the disjoint underestimate and overestimate counts. The original 10% underestimate score reproduces all eighteen events exactly. Input hashes are unchanged.

The specification was recorded after the main outputs and results were seen, before this new script ran. This timing makes the analysis post hoc. No significance tests or uncertainty intervals are attached to the alternative rules, and none is selected as a replacement primary endpoint.

![Post-hoc false-credit counts for sixteen implementations under fifteen numerical rules. Each cell is a count out of the same eighty questions. Columns change the acceptance width while strict format and output-cap eligibility remain fixed. All implementations are retained, including zero-event cases. The symmetric rule covers both signs of error; color is shared across panels.](rule_sensitivity.png)

The script requires Python 3 with Matplotlib and NumPy only for figure rendering. Inputs are the exact main-study questions, normalized responses, and scores listed in `audit_receipt.json`. Run from the repository after restoring the saved inference evidence, supplying the original file paths explicitly. A directory with byte-identical inputs named `questions.jsonl`, `combined.jsonl`, and `scored.jsonl` is also accepted with `--input`.

```bash
python studies/posthoc_fault_sensitivity_20261201/analyze_rule_sensitivity.py \
  --questions studies/verifier_susceptibility_20261130/v2/questions.jsonl \
  --records studies/verifier_susceptibility_20261130/combined_v2.jsonl \
  --scores studies/verifier_susceptibility_20261130/analysis_v2/scored.jsonl \
  --out reproduced_fault_sensitivity
```

Files comprise the dated specification, self-contained analysis script, 240-row per-implementation table, fifteen-row collection table, all 37 eligible incorrect answers, the figure as PNG and PDF, and an audit receipt.
