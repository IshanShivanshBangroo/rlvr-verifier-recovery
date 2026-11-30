# Optional GPU replay audit after qualification

Run this only after the full two-seed qualification finishes. The script checks the qualification manifest before loading a model and refuses partial runs. It performs one additional real development update in a separate process and output directory. The trained qualification models and original integration artifacts remain unchanged.

From the original T4 project directory:

```bash
python scripts/check_gpu_replay.py \
  --qualification-run results/qualification_training_t4/20261130T033115Z-development-33bc4814 \
  --integration results/qualification/t4_actual_update_check \
  --tasks results/qualification/qwen05b_gpu_fresh_64x8_cap32/tasks.json \
  --package-manifest PACKAGE_MANIFEST.json \
  --out results/qualification/t4_real_replay_audit
```

Choose a new output directory for any later attempt. Do not overwrite the original `before.pt`, `after.pt`, responses, evaluations or manifests. The original source package, Python/package versions, CUDA version and GPU model must match the recorded environment. A mismatch blocks execution; it does not establish a failed model replay.

## What is checked

1. Original artifact hashes, task identity, immutable model revision, integration-script identity and scientific source hashes.
2. After restoring `before.pt`, the actual adapter tensors, model buffers, optimizer state, scheduler state, Python/NumPy/CPU/CUDA RNG states, data cursor and optimizer-step count.
3. Sixty-four newly generated responses using the original eight questions, eight samples each, token cap 32 and generation batch four. Text, prompt/response token IDs, masks, completion flags, indices, scores and clean rewards must match the archived records.
4. One real update using those newly generated responses, followed by a new compact checkpoint. The complete logical checkpoint payload must match the archived post-update state, including frozen-base identity, tensors, optimizer moments and parameter groups, scheduler counters, RNG streams, cursor and step.
5. Sixteen fresh greedy outputs after checkpoint restoration, matching the original evaluation batch size and questions.

State comparisons inspect exact tensor and array bytes, scalar types and floating-point sign bits. They compare checkpoint contents rather than requiring byte-identical serialized `.pt` containers. Verified input checkpoints are copied into the new audit directory before loading, and original inputs are hashed again when the audit finishes.

## Interpretation and outputs

`manifest.json` reports each comparison, timing, memory, environment and mismatch examples. New responses, evaluations, the replayed checkpoint, input checkpoint copies and checksums are retained. A successful audit has `status: passed`, `passed: true`, one actual new policy update, and `original_inputs_unchanged: true`. Failure preserves its outputs and identifies the differing components. It never substitutes archived responses for newly generated responses to obtain a match.

The original integration manifest did not record every backend flag. The audit records the current flags and states that this part of the historical environment cannot be independently checked retrospectively. Exact reproduction of this one observed update is a narrower result than a general determinism guarantee.

This is evidence about implementation, restoration and replay of one development update. It does not establish capability regression, recovery superiority, generalization, publication readiness or replay of the complete multi-branch study.
