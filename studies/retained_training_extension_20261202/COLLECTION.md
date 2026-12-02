# Independent-history collection and prediction

The source is implemented and CPU-tested. No new training history, predictor result or GPU qualification is reported here. This study is separate from both the frozen optimizer-reset experiment and the three-history matched-depth extension.

The registry contains 36 genuinely new training histories: 24 development and 12 test histories, balanced across two fault rules and 30/60-round exposure. Each starts by loading the pinned base model with its own initialization seed and training a new five-round prefix. An old checkpoint is used only for a discarded technical qualification. It never initializes a scientific history.

The four repair arms are `continue`, `controlled_rollback`, `faulty_reset` and `clean`, each with 30 future rounds. They share fixed future prompt and RNG schedules. Controlled rollback restores pre-fault weights and Adam state, then uses that common new schedule. Equal future rounds do not equalize retained depth, optimizer updates, response tokens or time. The separate matched-depth runner addresses retained rollout depth.

## Work and storage

The fixed collection contains 7,740 training rounds and 495,360 sampled training responses. It also contains 589,824 endpoint responses and 18,432 diagnostic responses. These are expected counts, not observed data. There are 512 training, 256 diagnostic and 1,024 endpoint question identities, with disjoint operand pairs. The saved checkpoints at repair 0/10/20/30 can be evaluated later on the six-task panel.

At the earlier T4 timing, training alone would take about 29.5 hours and batch 16 greedy evaluation about 38.4 hours. Checkpoint, model-loading and backup time are additional. Those estimates are arithmetic projections from a different completed run; current qualification and runtime measurements take precedence. This is a multi-session study, not a promise of completion within one Colab session. It may still be statistically inconclusive.

Every five rounds, the collector commits a checkpoint and log-prefix hashes, then writes a persistent snapshot for the active history. It alternates checkpoint slots using a committed sequence number, so an interruption cannot overwrite the currently committed checkpoint. Two recent persistent snapshots are retained per history. Retained stage and evaluation checkpoints increase storage use. Keep the prepared directory and the persistent history snapshots together for recovery.

## Preparation

Run these commands from this study directory after restoring the trusted original and late-study inputs. The paths below show the known original run identity; set them to the actual restored paths in the selected runtime. Do not run ordinary notebook “run all” cells that start unrelated experiments.

```bash
ORIGINAL_RUN=/content/rlvr-late-repair-input/results/research_t4/20261130T053915Z-research-4cdace5f
LATE_RUN=/content/rlvr-late-repair-run
COLLECTION_PREPARED=/content/independent-repair-prepared
COLLECTION_OUTPUT=/content/independent-repair-run
COLLECTION_BACKUP=/content/drive/MyDrive/RLVR_Verifier_Recovery/independent_repair_20261202

python collect_histories.py prepare \
  --registry predictor_design.json \
  --core ../state_repair_extension_20261201/prepared_v2/core_bundle \
  --old-splits "$ORIGINAL_RUN/splits.json" \
  --qualification-checkpoint "$ORIGINAL_RUN/seed_1173/checkpoints/never_fixed/final.pt" \
  --exclusion "$LATE_RUN/holdout.json" \
  --exclusion ../state_repair_extension_20261201/prepared_v2/holdout.json \
  --exclusion prepared_evaluation_v2/spread_suite.json \
  --out "$COLLECTION_PREPARED"

python "$COLLECTION_PREPARED/collect_histories.py" check \
  --prepared "$COLLECTION_PREPARED"
```

Preparation copies the frozen core and records the trusted qualification checkpoint's exact archive, member, byte count and digest. It does not bundle checkpoint bytes. The resulting source bundle is portable and may be committed without a model-state binary. Do not edit its code, registry, questions or schedules. Use a new preparation directory for a documented amendment before any affected outcomes are observed. Keep all failed qualifications and interrupted attempts.

## Materialize the trusted qualification source

The source bundle intentionally omits `qualification_source.pt`. Before qualification, restore only the declared member from the preserved original archive. No model is loaded by this command.

```bash
ORIGINAL_ARCHIVE=/content/original_research_archive.zip
python "$COLLECTION_PREPARED/collect_histories.py" materialize-source \
  --prepared "$COLLECTION_PREPARED" --archive "$ORIGINAL_ARCHIVE"

python "$COLLECTION_PREPARED/collect_histories.py" check \
  --prepared "$COLLECTION_PREPARED"
```

Use the actual path of the already preserved archive. The command verifies the entire archive against SHA-256 `482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807`, then extracts the single declared original seed 1173 never-corrected final checkpoint. The member must contain 6,620,153 bytes and match SHA-256 `e02972547f5ce275a7f2610f2d5664c34fb5038f09c68968c1c482ba89d71a0d`. A wrong archive or checkpoint fails without extraction into the destination. Existing valid materialization is reused.

`check` reports `missing_materialization_required` while source bytes are absent. Qualification stops with an explicit error before loading the model until materialization succeeds. The checkpoint and materialization receipt are runtime files, not tracked source files; their presence does not change the freeze or any scientific setting.

## Real GPU qualification

The current implementation requires one T4 and the pinned model revision. It uses only old development questions, executes a real optimizer update, deliberately disturbs the disposable state and verifies complete restoration. It discards that update. A no-update qualification fails; no favorable prompts are substituted.

```bash
python "$COLLECTION_PREPARED/collect_histories.py" qualify \
  --prepared "$COLLECTION_PREPARED" \
  --out /content/independent-repair-qualification
```

A CPU software test or the old experiment's qualification cannot replace this receipt. The runtime used for collection must match its recorded model/runtime metadata. Evaluation batch 16 is fixed; this package does not assume batch 128 equivalence.

## Development histories

```bash
python "$COLLECTION_PREPARED/collect_histories.py" run \
  --prepared "$COLLECTION_PREPARED" \
  --qualification /content/independent-repair-qualification/qualification.json \
  --out "$COLLECTION_OUTPUT" \
  --backup-root "$COLLECTION_BACKUP" \
  --phase development --max-hours 5
```

If it pauses at the wall-time budget, repeat the same command to resume. Do not change the history list or remove unsuccessful conditions. The 24 development histories must finish before the following full-data export and fit succeed.

```bash
python "$COLLECTION_PREPARED/audit_predictor_collection.py" \
  --prepared "$COLLECTION_PREPARED" --run "$COLLECTION_OUTPUT" \
  --split development \
  --features-out /content/development_features.json \
  --outcomes-out /content/development_outcomes.json

python "$COLLECTION_PREPARED/predictor.py" fit \
  --registry "$COLLECTION_PREPARED/registry.json" \
  --features /content/development_features.json \
  --outcomes /content/development_outcomes.json \
  --out /content/fitted_repair_predictor.json
```

The independent auditor rescores saved responses and checks their question identities, reward rules, schedules, update counts, source hashes and coverage. It writes new files and never certifies records that have not been collected. All fitted normalization and the prespecified simple threshold comparator use development histories only.

## Held-out features and sealed decisions

This phase generates each test history's prefix and discovery states and diagnostic responses. It does not generate test repair endpoints.

```bash
python "$COLLECTION_PREPARED/collect_histories.py" run \
  --prepared "$COLLECTION_PREPARED" \
  --qualification /content/independent-repair-qualification/qualification.json \
  --out "$COLLECTION_OUTPUT" \
  --backup-root "$COLLECTION_BACKUP" \
  --phase test_features --max-hours 5

python "$COLLECTION_PREPARED/audit_predictor_collection.py" \
  --prepared "$COLLECTION_PREPARED" --run "$COLLECTION_OUTPUT" \
  --split test --features-out /content/test_features.json

python "$COLLECTION_PREPARED/predictor.py" predict \
  --registry "$COLLECTION_PREPARED/registry.json" \
  --features /content/test_features.json \
  --model /content/fitted_repair_predictor.json \
  --out /content/sealed_test_predictions.json
```

Keep the fitted model and sealed predictions unchanged. No test outcomes may be used to change the features, penalty, target, threshold or stopping rule.

## Held-out outcomes and evaluation

```bash
python "$COLLECTION_PREPARED/collect_histories.py" run \
  --prepared "$COLLECTION_PREPARED" \
  --qualification /content/independent-repair-qualification/qualification.json \
  --out "$COLLECTION_OUTPUT" \
  --backup-root "$COLLECTION_BACKUP" \
  --phase test_outcomes --max-hours 5 \
  --predictions /content/sealed_test_predictions.json

python "$COLLECTION_PREPARED/audit_predictor_collection.py" \
  --prepared "$COLLECTION_PREPARED" --run "$COLLECTION_OUTPUT" \
  --split test --features-out /content/test_features_rechecked.json \
  --outcomes-out /content/test_outcomes.json \
  --predictions /content/sealed_test_predictions.json

python "$COLLECTION_PREPARED/predictor.py" evaluate \
  --registry "$COLLECTION_PREPARED/registry.json" \
  --features /content/test_features_rechecked.json \
  --model /content/fitted_repair_predictor.json \
  --predictions /content/sealed_test_predictions.json \
  --outcomes /content/test_outcomes.json \
  --out /content/test_predictor_results.json
```

Before starting test outcomes, the collector checks the sealed file's integrity, registry identity, complete test-history coverage and discovery-checkpoint hashes. Final evaluation compares the model with always continue, always rollback, a development-selected constant action and the prespecified development-selected threshold baseline. It reports every test history and uncertainty across the fixed fault/exposure mixture. Three test histories per condition are a small sample. A null or adverse result remains a result to report.

The public site may say the study is prepared or running while this work proceeds. It must not say the predictor works, spillover is absent or a causal explanation is established until the relevant audited evidence exists.
