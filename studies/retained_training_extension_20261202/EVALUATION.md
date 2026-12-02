# Saved-checkpoint evaluation

This evaluation answers two limited questions. How does the original clean policy at 35 retained rounds perform on the exact addition questions used in the late-repair comparison? Do the saved policies show different error patterns on arithmetic and simple numeric control tasks beyond subtraction?

The clean35 comparison is post-hoc and reuses a holdout whose earlier results are already known. It supplies a missing descriptive reference; it does not make the original rollback-versus-continuation contrast a clean causal estimate. The new question panel is fixed before inference, but all three training histories are reused. Neither panel provides independent training-seed replication.

`prepared_evaluation_v2/evaluation_manifest.json` binds the source archives, checkpoint identities, original model code, numerical environment, question files, scorer and evaluation code. Its status is `prepared_not_run`. Software fixtures are not model results.

## Fixed coverage

- The original clean round-35 policy in each of three histories receives the existing 2,048 addition questions: 6,144 responses.
- All 81 available original and late-final checkpoints receive the same 768-question panel: 62,208 responses.
- The six tasks each contain 128 questions: decimal addition, decimal subtraction, decimal multiplication, two-step addition/subtraction, selecting the larger decimal, and copying a decimal.
- Addition contains 64 questions with a fractional carry and 64 without one. These strata are descriptive.
- Total scheduled inference is 68,352 responses. No training update is performed.

The numeric operand exclusion rule is operation-blind and unordered. The preparation excludes original questions, the late-repair holdout, the complete recorded prior operand inventory, and the separately frozen state-repair holdout. It also prevents shared operand pairs across new tasks. This is a declared numeric-identity rule, not a claim that arbitrary language paraphrases or latent solution patterns are independent.

The first checks use clean35, followed by the late-final checkpoints and then the remaining original checkpoints. This order is fixed. Every task and checkpoint must be reported. Early partial output is incomplete, including when its differences appear favorable. Low clean accuracy on a task is a floor limitation; it cannot support a claim that the fault had no effect. This panel examines local transfer across a small numeric task family, not general reasoning or language behavior.

## Execution in the original numerical environment

Use a fresh Python process with the frozen T4, FP32, model revision and package versions recorded in the manifest. The runner checks exact runtime identity, then checks batch-16 versus batch-64 outputs on fixed old-development prompts before making any new-panel calls. A mismatch stops the attempt. Any change requires a documented amendment before fresh inference.

The two archive arguments are the preserved completed archives, with SHA-256 identities recorded in the evaluation manifest. Put the output in a new persistent directory, separate from the prepared inputs and previous experiments.

```bash
python evaluation.py run \
  --prepared prepared_evaluation_v2 \
  --original-archive ORIGINAL_COMPLETED_ARCHIVE.zip \
  --late-archive LATE_COMPLETED_ARCHIVE.zip \
  --out NEW_PERSISTENT_EVALUATION_DIRECTORY
```

Rerun the identical command after interruption. Each complete batch is written atomically and checked before reuse. The runner checks that policy tensors and buffers remain unchanged during inference. It preserves technical qualification attempts and records a hash-bound receipt for each checkpoint. It never edits source checkpoints.

```bash
python evaluation.py audit \
  --prepared prepared_evaluation_v2 \
  --out NEW_PERSISTENT_EVALUATION_DIRECTORY
```

The audit independently rescores raw text using exact rational arithmetic, checks question identities, reference arithmetic, token and truncation records, checkpoint identity, response coverage and execution receipts. Missing batches or receipts block completion. The resulting counts retain each history, checkpoint and task; they do not collapse repeated questions into independent training histories. Joint claims across tasks need multiplicity-aware uncertainty, and absence of a detected difference is not an equivalence result.

## Matched retained training

After the separate frozen training runner completes all three histories, attach its complete 21-checkpoint index to the unchanged question panel:

```bash
python evaluation.py attach \
  --prepared prepared_evaluation_v2 \
  --training-run MATCHED_TRAINING_DIRECTORY \
  --out NEW_MATCHED_EVALUATION_PREPARATION

python evaluation.py run \
  --prepared NEW_MATCHED_EVALUATION_PREPARATION \
  --checkpoint-root MATCHED_TRAINING_DIRECTORY \
  --original-archive ORIGINAL_COMPLETED_ARCHIVE.zip \
  --late-archive LATE_COMPLETED_ARCHIVE.zip \
  --out NEW_MATCHED_EVALUATION_DIRECTORY
```

This evaluates all seven saved stages per history, plus the six static clean95 and continue95 policies, on the unchanged spread panel, for 20,736 responses. The three final rollback95 policies and six static comparison policies also receive 2,048 fresh addition questions each, adding 18,432 responses. The matched evaluation therefore requires 39,168 responses. This primary set excludes all old operand inventories, the spread panel, and the frozen predictor training, diagnostic and endpoint pools. It was fixed before any new model output. Attachment requires the completed training manifest, all 21 checkpoint stages, and a passed source-bound independent training audit covering 11,520 responses and 180 rounds. Changed raw training records, configuration, checkpoints or receipts block attachment. It does not change the question panel after outcomes are observed. Equal retained rounds still do not imply equal optimizer updates, generated tokens, wall time or identical training exposure.

## Software verification

```bash
python -m unittest discover -s . -p 'tests_evaluation.py' -v
```

These tests use temporary response fixtures to check exact scoring, boundary cases, operand exclusions, interrupted batches, resumption, identity checks and completion requirements. They produce no experimental evidence.

## Paired analysis

The `analyze` command first reruns the independent scoring audit and checks it against the saved audit and raw hashes. The matched primary comparison is rollback95 minus continue95 on the same 2,048 questions, averaged equally over the three histories. Clean95 comparisons are secondary. The 19,999-resample bootstrap keeps each question's complete three-history vector together, uses fixed seed 2026120212, and reports pointwise conditional intervals alongside Hoeffding sensitivity bounds. These intervals do not represent new-history uncertainty or establish equivalence.

```bash
python evaluation.py analyze \
  --prepared NEW_MATCHED_EVALUATION_PREPARATION \
  --out NEW_MATCHED_EVALUATION_DIRECTORY \
  --analysis-out NEW_MATCHED_ANALYSIS_DIRECTORY
```

For the completed saved-checkpoint evaluation, the same command with `--late-archive LATE_COMPLETED_ARCHIVE.zip` reports the post-hoc identity `(rollback35 - continue95) = (rollback35 - clean35) + (clean35 - clean95) + (clean95 - continue95)`, using the exact old 2,048-question holdout and seed 2026120209. Historical raw responses are independently rescored from the hash-verified archive. Each term gets a paired conditional interval, and all per-history counts are retained. This is an algebraic decomposition, not a causal attribution of the difference to training depth.
