# 1.5B development qualification

Status: prepared, **not executed**. This package checks technical feasibility for
Qwen2.5-1.5B-Instruct revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
It produces no recovery-effect estimate and does not certify later source checkpoints.

The shared training implementation is unchanged. Settings are FP32, rank-eight
LoRA on `q_proj`/`v_proj` with alpha 16 and zero dropout, few-shot prompts,
eight responses per prompt, at most 32 new tokens, exact clean rewards,
AdamW learning rate 0.0001 with zero weight decay, gradient clipping at 1,
update microbatch 1, generation batch 4, and greedy evaluation batch 16.
Sampling uses the core's temperature 1, top-p 1, top-k 0 policy.
No quantization, CPU offload, alternate precision, or batch fallback is allowed.

The original private archive must match SHA-256
`482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807`
and size 468397961 bytes. Its original `splits.json` member must match
`f7fa024e7a6d5a8bf977fef1be5cdccd0545dd8f371ab71a7460653bb120174a`.
Only its 32 old development questions (`dev-00000` through `dev-00031`) are
available to the model. The existing v2 holdout is read only to check operand
identity disjointness, never to generate responses, score policies, or choose settings.
No new questions are generated.

The fixed stopping rule, established before any 1.5B calls, is at most four
consecutive batches of eight old development questions, in file order, with
eight sampled responses each. The first batch containing within-prompt exact
reward variation supplies one real policy update; previous batches are discarded.
This permits at most 256 sampled responses. If all four batches have constant
within-prompt rewards, the run stops with a retained failure and records that
update feasibility remains unqualified. Rewards are never altered to force an
update. No seeds or prompts are searched beyond this fixed sequence.

After the update, the runner restores both its before and after checkpoints.
It compares adapter and buffer bytes, optimizer and scheduler state, Python,
NumPy, CPU and CUDA random states, data cursor, and optimizer step. The shared
checkpoint loader also validates the immutable base identity and frozen weight
digest. Sixteen greedy responses on old development questions then exercise the
evaluation batch. Development accuracy is descriptive, with no accuracy threshold.
Memory peaks include this final evaluation. Generation, update, checkpoint and
evaluation times are observed separately.

Run only after the active 0.5B experiment releases the GPU. From the repository
root, input-only validation is:

```bash
python studies/model_scale_replication_1p5b/qualification/run_qualification.py --check-inputs
python studies/model_scale_replication_1p5b/qualification/test_qualification.py
```

The first command verifies tracked identities and disjointness without importing
Torch or starting a GPU. Supply the private archive to additionally verify its
identity. GPU execution requires that archive and a new private output directory:

```bash
python studies/model_scale_replication_1p5b/qualification/run_qualification.py \
  --original-archive /content/drive/MyDrive/RLVR_private/original-results.zip \
  --out /content/drive/MyDrive/RLVR_private/model_scale_1p5b/qualification-001
```

Use the actual private archive path. The output directory must be outside the
repository and must not already exist. On storage supporting POSIX permissions,
the directory is private to the current user. Keep it in private persistent
storage, never in a public site or repository. The runner does not upload files.
It verifies Python, CUDA, package versions, and Tesla T4 identity against the
recorded original GPU pilot before loading the model; mismatches stop execution.

`manifest.json` is the qualification receipt, with `status`, `passed`, exact
configuration and input hashes, resolved model and runtime, per-batch records,
update details, restoration hashes, observed time, and memory. `checksums.json`
binds retained output bytes. Failures retain a failed manifest, traceback,
available responses/checkpoints, and source snapshot. An existing directory is
never overwritten or resumed automatically.

Downstream source collection must require a completed, passed receipt matching
this configuration and model identity. These disposable qualification checkpoints
must never initialize scientific histories. A fresh three-seed 1.5B source
collection and separate post-source qualification remain necessary.
