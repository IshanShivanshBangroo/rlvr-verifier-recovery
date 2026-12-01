# Local code and reproducibility review

Reviewed 1 December 2026. This review made no model calls, ran no training, and
did not change the frozen experiment. The future-run guard is an additive
utility; it is not part of the historical protocol or evidence.

## Passing checks

| Check | Observed result |
| --- | --- |
| Frozen follow-up unit suite | 25 tests passed |
| Original reporting unit suite | 5 tests passed |
| Additive preflight-guard regression suite | 9 tests passed |
| Follow-up source identities | All 10 files match the retained freeze |
| Inherited core source identities | All retained core files match the freeze |
| Fresh arithmetic split | 4,096 distinct unordered operand pairs; zero overlap with 6,703 recorded exclusions |
| Pre-freeze batch compatibility receipt | Passed; six seed/checkpoint comparisons report identical outputs for batches 16 and 64 |
| Independent parser comparison | 5,390 cases, 32,340 Boolean field comparisons and exact parsed values agree with the core evaluator |
| Exact paired test calculation | Nine comparisons agree with SciPy's binomial test, including extreme counts at 2,048 observations |

The parser checks include signed and zero answers, numerical boundaries,
malformed grouping, duplicate markers, bare final lines, scientific notation
and truncation. These are software checks, not additional experimental results.

The analysis keeps question identities paired across conditions and averages
the three fixed seed differences within each question before resampling. It
rejects missing or duplicate observations and altered question contents. The
recovery implementation requires a discovery gap greater than five points in
every seed, followed by three scheduled gaps no greater than five points.

## Resume issue and additive guard

The frozen runner assigns `preflight = (out / 'preflight.json').exists()`.
It also writes that file before raising on a failed compatibility check.
Consequently a later direct resume could skip a failed check. This review does
not infer that such a resume occurred in the completed experiment. The archived
runtime receipt was checked directly in Colab and records `status=passed`,
`responses_identical=true`, declared batch size 64, and zero fresh holdout calls
or policy updates during preflight. This publication package retains only
`run_proof/preflight_summary.json`, containing aggregate status, 64 matching
response-record comparisons, configuration checks and the full runtime record's
hash. The full receipt remains separate because it includes raw responses and
token arrays. The summary is a post-run derived artifact, not a replacement for
the preparation-preflight receipt bound by the frozen protocol.

`guarded_late_repair.py` rejects an existing failed, malformed or incomplete
status record, a nonboolean success flag, a mismatched batch, and a receipt
reporting fresh held-out calls or policy updates. It also checks the selected
runner and configuration against the preparation hashes. It never deletes a
failed receipt. With no runtime receipt, the original runner must perform its
check. With `--check-only`, the wrapper never invokes training code.

The new tests specifically prove that a persisted failed receipt blocks the
subprocess on a later resume and remains unchanged. All subprocesses are mocked.
Run the additive suite from this release directory with
`python -m unittest discover -s reproduction -p 'test_preflight_guard.py' -v`.

The guard applies only to optional future GPU execution. Analysis and plot
reproduction from completed records should not invoke the training runner.

## Verification limits

The independent score audit reconstructs exact answers and checks saved text,
counts and finish metadata. It does not independently decode token IDs, verify
EOS semantics, or prove each optimizer update. The latter claims depend on the
hashed source, checkpoint and execution evidence. Hash agreement establishes
unchanged bytes; it is not a substitute for checking computations.

For a complete reproduction, verify the saved archive, rerun the frozen analysis
on raw records, and render using the run directory. Table-only rendering checks
arithmetic consistency and receipts but does not reconstruct secondary bootstrap
intervals. The subsequent live Colab replay reproduced all seven analysis tables and both
receipts byte for byte from the raw records. All 94 archive members passed ZIP
CRC verification. `run_proof/REANALYSIS_VERIFIED.json` records that separate
execution check. `run_proof/COLAB_FIGURE_RECEIPT.json` additionally records
rendering with raw-file hashes rechecked and scientific inputs unchanged.

The recorded training environment uses Python 3.13.16, Torch 2.14.1+cu130,
NumPy 2.4.6, FP32 and a Tesla T4. Broad package ranges are insufficient to promise
identical future training. CPU reanalysis of saved responses is a different
reproducibility claim from an exact GPU rerun.

Scientific limits remain one small model, three selected training histories,
one numerical fault and a fixed repair budget. Fresh questions are not new
training replications. Full-state rollback changes several coupled components
and retained training depth. Conditional intervals do not estimate future-seed
variation, and equal rounds do not establish equal computation. The exclusion
inventory covers recorded arithmetic pairs; it does not establish exhaustive
exclusion of natural-language problems or pretraining examples.
