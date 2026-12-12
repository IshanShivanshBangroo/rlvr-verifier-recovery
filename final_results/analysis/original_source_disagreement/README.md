# Full reset versus retention in the original 0.5B and 1.5B runs

An exploratory sensitivity check on decimal addition. Each pair links one question and one history at one scale. WC denotes wrong after faulty training and correct after clean training at round 0. CW reverses those labels. WW and CC mean both sources were wrong or both correct. A gain means full reset alone answered correctly. A loss means retention alone answered correctly. Only the original full-reset and retain arms enter this comparison.

## Findings

Among pairs where the two optimizer choices differed in correctness **after faulty training**, the fraction in WC or CW was as follows.

| Scale | Round 10 | Round 20 | Round 30 |
|---|---:|---:|---:|
| 0.5B | 81/94 | 42/72 | 18/62 |
| 1.5B | 40/40 | 26/26 | 26/26 |

At 1.5B, all 17 endpoint gains came from WC and all 9 losses from CW. At 0.5B, 19 of the 39 gains came from WW and 15 of the 23 losses came from CC. Concentration in the source-disagreement groups was strongest early at 0.5B.

The **faulty** window contribution was positive for WC and negative for CW in every history. For the interaction (faulty contribution minus clean), WC was positive in all six histories. CW was negative in five and zero in history 21173. At round 30 the faulty net count was positive for WC in six histories and negative for CW in five, with a tie in history 1271.

| Scale | WC faulty, pp | CW faulty, pp | All faulty, pp | WC interaction, pp | CW interaction, pp | All interaction, pp |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | +2.203 | −0.488 | +2.170 | +2.908 | −1.074 | +1.780 |
| 1.5B | +1.421 | −0.293 | +1.128 | +1.324 | −0.174 | +1.215 |

All totals include WW and CC. Each group's contribution uses the entire history (512 pairs) or model (1,536 pairs) as denominator. Round weights are 1/6, 2/6, 2/6 and 1/6 for rounds 0, 10, 20 and 30. Question IDs repeat across histories and scales. The 1.5B comparison shares source histories and full-reset outcomes with the counter control. These descriptive counts cannot isolate a model-size effect or provide an independent replication.

## Reproduction

Run `python parent_accounting.py` with Python 3.11 or later. It reads `paired_correct.csv`, checks 48 archived totals and writes `parent_decomposition.csv` with all four groups, both source conditions, every round, per-history estimates and pooled totals. A given question can occur in several groups across histories.

For the original raw checks, run `python parent_accounting.py --raw /path/to/completed_05b_full_text /path/to/completed_15b_independent_20261211/export/parent`. The script checks identical question tokens, operands and gold targets across all histories and scales, matching source checkpoint and trainable-parameter hashes in the 12 initialization pairs, optimizer policies and exactly matching round-zero decodes within each pair. It checks all 49,152 decimal-addition answers against the exact operand sum. The file `source_checks.json` records input hashes. No additional inference or training is performed.
