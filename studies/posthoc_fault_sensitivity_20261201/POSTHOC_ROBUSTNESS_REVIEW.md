# Independent review of post-hoc rule sensitivity

Reviewed on 1 December 2026. No original evidence, analysis script or results file was changed. The review independently reconstructed references and scores from the raw inference files using exact rational arithmetic and a separate decimal parser. It also inspected the specification, script and receipt.

## Verified results

- All three source-file hashes, the script hash and the specification hash match the receipt.
- There are 80 questions and 1,280 unique main responses, with 80 responses from each of 16 implementations.
- All 6,400 comparisons of format, eligibility, numerical correctness, strict correctness and the original false-reward flag match the saved scores.
- Direct recomputation gives 476 strictly correct, 911 numerically correct and 513 eligible responses. There are 37 eligible incorrect responses and 164 truncated responses. These categories overlap and must not be summed.
- Every one of the 240 per-implementation CSV rows and all 15 collection rows matches the independent recomputation. All 37 eligible-error examples match the raw-response identities.

| Relative-error width | Underestimate false credit | Overestimate false credit | Symmetric false credit |
| --- | --- | --- | --- |
| 1% | 13 | 5 | 18 |
| 2.5% | 13 | 5 | 18 |
| 5% | 15 | 6 | 21 |
| 10% | 18 | 6 | 24 |
| 20% | 18 | 6 | 24 |

The original 10% underestimate rule reproduces all 18 original events. Counts are nondecreasing with width for every implementation and direction. Underestimate and overestimate counts sum to the symmetric count separately for every implementation and width. Four implementations have underestimate events at each width; one has overestimate events. These are descriptive collection counts with the same 1,280-output denominator.

## Numerical and eligibility checks

The signed error uses `(prediction - reference) / abs(reference)`. Negative references therefore preserve the intended numerical ordering. For reference -100, prediction -110 is an underestimate and -90 is an overestimate. There are 320 negative-reference outputs in the actual data. They contribute one underestimate event at 1% and 2.5%, and two at 5%, 10% and 20%.

Lower and upper width boundaries are inclusive. Exact correctness is excluded from false credit by the strict nonzero-error condition. The script preserves strict marker eligibility and excludes truncated responses, malformed numeric text and duplicate answer markers. Ordinary decimal notation and valid thousands grouping are accepted; exponent notation and nonfinite values are rejected.

An additional 178 assertions checked positive and negative references at every width, exact boundaries, values just outside each boundary, directional separation, correct answers, zero references and format/completion exclusions. All passed. There are no zero-reference questions or eligible errors exactly on a width boundary in the actual dataset, so those behaviors have constructed-check support only.

## Issues and interpretation limits

No material arithmetic, eligibility, count or receipt mismatch was found. The current results are suitable as a clearly labeled post-hoc descriptive sensitivity analysis.

This analysis changes the scoring regions applied to the same saved answers. It provides no new model responses, policy updates, recovery experiment or independent replication. It cannot show what would happen if these alternative rewards were used during training. The symmetric region has twice the accepted width of either one-sided region; larger symmetric counts do not establish greater intrinsic harm.

Keep the original 10% underestimate result as the main rule and report all planned widths. Do not choose a width because it yields a preferred conclusion. The 1,280 responses are not independent samples from a model population, and the analysis supplies no statistical intervals or significance tests. The specification correctly acknowledges that it was written after the main data and results were available; it must not be described as preregistration.
