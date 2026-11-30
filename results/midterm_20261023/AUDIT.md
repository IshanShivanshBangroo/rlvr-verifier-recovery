# Independent audit of the completed midterm pilot

Audit status: **PASSED**.

The saved October 23, 2026 run contains 1,024 responses from two Qwen2.5-Instruct sizes on decimal addition and GSM8K. This audit checks the existing records without regenerating responses or updating model weights.

Original archive: `20261023T204049Z-228c4da0.zip`

SHA-256: `48cb69f5fae2dd843026fbeeef33b87727dc36d737cade087f4ae4154d5bdee8`

All original files remain unchanged. The script independently checks every response score, all 18 recorded file hashes, archive extraction, unique IDs, 128 complete groups of eight, task consistency, the 32 decimal reference sums, group advantages and the saved aggregate tables.

| Model | Task | Responses | Correct | Questions solved at 8 | Added false rewards | Other eligible wrong | Format failures | Token-limit hits | Format or completion failures |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | decimal_addition | 256 | 7 | 3/32 | 48 | 117 | 84 | 0 | 84 |
| Qwen2.5-0.5B-Instruct | gsm8k_test | 256 | 1 | 1/32 | 0 | 49 | 206 | 5 | 206 |
| Qwen2.5-1.5B-Instruct | decimal_addition | 256 | 1 | 1/32 | 2 | 0 | 253 | 0 | 253 |
| Qwen2.5-1.5B-Instruct | gsm8k_test | 256 | 35 | 21/32 | 0 | 18 | 203 | 3 | 203 |

Format failures and token-limit hits can overlap. The non-overlapping outcome partition is correct, added false rewards, other eligible wrong, and format or completion failures.

For the 0.5B decimal condition, the systematic rule adds 48 false rewards. It places eight in groups containing a correct response and reduces mean correct-response advantage by 0.695916. Only seven correct responses in three groups contribute. The comparison remains exploratory.

## Scope of this audit

- This is an independent reanalysis of saved October responses, not a new model execution.
- The original experiment used fixed model weights and performed zero policy updates.
- Truncation and hardware fields are checked as saved metadata; tokens and GPU execution are not independently rerun here.
- GSM8K reference answers are preserved from the original source; only generated decimal sums are independently recomputed here.
- Random assignment and bootstrap files are hash-verified; this script does not regenerate their Monte Carlo samples.
- These results cannot establish learned regression, cross-task spread, persistence, recovery, or publication readiness.

Run from the repository root with `python scripts/audit_midterm.py`. Machine-readable details are in `audit.json`.
