# After the T4 qualification

Keep the running notebook's source and package unchanged. The following tools run after results are downloaded and do not generate model outputs or update a policy. Use the frozen scientific source version that produced the qualification.

## Preserve the completed evidence

Retain the fresh GPU calibration directory, its independent audit, the GPU update check and the complete two-seed training directory, including compact checkpoint files. The training manifest must say `completed` and contain both seeds, 173 and 271. A partial run cannot pass the analysis.

The portable package's hash is `1ad66305e4449f9bc3581917e0ccf662ae122b8b56f8c141b2576381e73e7120`. The later compatibility and guarded-preparation scripts are separate additions. They do not alter this uploaded package or its recorded scientific source hashes.

## Recompute the declared decisions

Run the analysis against the complete training directory, with a new output directory:

```bash
python scripts/analyze_qualification_training.py \
  --run PATH_TO_COMPLETED_QUALIFICATION \
  --out results/qualification_analysis_t4
```

This command requires the run inventory and checkpoint-lineage audit and independent rational-arithmetic rescoring to pass. It checks exposure, random-placement opportunities, the paired target deficit, screening selection, fresh baseline evaluation and pre-fault competence loss. Read the JSON's `all_declared_eligibility_gates_passed` alongside the actual effect sizes and intervals. A passed development threshold is not statistical proof or a publication verdict.

If any declared gate fails, retain and report that outcome. Do not run a confirmatory recovery experiment under an unsupported claim that the model has already regressed. A changed design is a new development attempt with its own rationale and data.

The old analyzer's `precision_planning` field describes the clean-versus-faulty contrast. It cannot determine precision for a future rollback-versus-correction endpoint. Use `CONFIRMATORY_PRECISION.md` for that future decision.

## Export baseline evidence without rewriting it

Only a completed and independently verified fresh calibration can be exported:

```bash
python scripts/export_calibration_evidence.py \
  --source PATH_TO_GPU_CALIBRATION \
  --out results/derived_gpu_calibration_evidence
```

The existing preparation code expects three older metadata fields. The export maps the stage name, adds `source_hashes` from `source_sha256`, and adds the one-element `config.styles` list from `config.style`. It retains every original field, copies the original manifest and raw files unchanged, and records the derivation and checksums. Both schema-specific independent audits must pass. This operation is not an additional experiment and does not establish a training deficit.

## Prepare a future study only if justified

Use a separately written future protocol and a new configuration that retains the qualified scientific settings: eight questions per round, eight responses per question, cap 32, the same prompt and verifier, LoRA rank 8 and learning rate 0.0001. Add the five specified conditions and 30 recovery rounds, with evaluations every ten rounds. Use at least three fresh training seeds, a fresh split seed and at least 2,048 held-out questions per task under the conservative precision plan.

Do not use the earlier `research_template.json` unchanged: its two-question batches and cap 24 do not match this qualification. The unrun `configs/research_t4_qualified_2048_template.json` contains matching settings and the conservative precision choice. It proposes training seeds 1173, 1271 and 1379 and split seed 871032. An identity-only check found no overlap among its 4,768 problem pairs and 1,632 preceding/planned-development pairs; the guarded preparation must repeat this check against the actual completed evidence and any additional attempts.

```bash
python scripts/prepare_qualified_research.py \
  --template PATH_TO_NEW_RESEARCH_CONFIG \
  --baseline-manifest results/derived_gpu_calibration_evidence/manifest.json \
  --development-run PATH_TO_COMPLETED_QUALIFICATION \
  --protocol PATH_TO_FUTURE_PROTOCOL \
  --additional-identities PATH_TO_ANY_OTHER_DEVELOPMENT_TASKS_OR_DIRECTORY \
  --out-dir results/prepared_recovery_study
```

Omit `--additional-identities` only when there were no other development or failed calibration attempts beyond the supplied 384 prior identities, the qualification and the chosen baseline. Repeat it for additional files or directories. Directories are scanned for `tasks.json` and `splits.json`. Exclusion is based on unordered operand identities, never on future model correctness.

This guarded command recomputes the stronger qualification gates, checks future precision and setting requirements, retains the complete derived-baseline export, checks all supplied prior identities, and finally invokes the unchanged legacy evidence checks. The outer `decision.json` must report `ready: true`; a nested legacy decision alone is insufficient. Preparation launches no training. Review the frozen source/configuration, projected GPU cost and printed command before executing the future study.

Interpret an absence of regression, weak random-control exposure or wide uncertainty as measured limits of this design. Report them directly rather than replacing them with planned numbers or general claims about model capability.
