# Preparing an independent research run

`configs/research_template.json` is an **unrun future GPU study**. It specifies three training seeds, five branches, 256 test problems per task, eight responses per training prompt, and three post-discovery evaluation points. It does not describe completed results.

`configs/development_for_research_gate.json` supplies a matching, larger development configuration with two seeds and 256 evaluation problems per task. It is also unrun. The smaller development configurations remain useful exploratory checks, but their sample sizes do not meet this gate.

Before using it, finalize the written protocol and obtain a completed baseline calibration with the intended model, prompt, parser, token cap and recorded sampling distribution. Calibration measures responses without a training objective; its four responses per prompt do not need to match the eight-response training groups. The completed development training evidence must match the proposed model, prompt, parser, objective, training group size, update settings, token cap and scientific source versions. At least two development training seeds must demonstrate the required deficit. The current small CPU study is exploratory; its smaller response groups and test set do not automatically qualify it for this template.

```bash
python scripts/prepare_research.py \
  --template configs/research_template.json \
  --baseline-manifest PATH_TO_CALIBRATION/manifest.json \
  --development-run PATH_TO_COMPLETED_DEVELOPMENT_RUN \
  --protocol PATH_TO_FINAL_PROTOCOL.md \
  --out-dir prepared/research_v1
```

Repeat `--development-run` when the evidence spans separate runs. The output directory must be new. The command copies the original evidence files needed by the gate, saves exact source and protocol bytes, generates the proposed splits, and checks unordered operand pairs against **all supplied** baseline and development records. Supply every development run whose prompts informed the final design; the helper cannot detect omitted exposure. The separation check covers every proposed split, including its training set.

A successful preparation exits with code 0 and writes `decision.json` with `ready: true`. It still contains no confirmatory experiment results. Use its printed command to run the frozen source copy. A failed gate exits with code 2, retains its evidence and reason, and leaves `gate.json` with `passed: false`. Do not manually change that flag or reinterpret a failed preparation as a completed study.

The baseline gate requires at least 128 selected-style responses, strict accuracy of at least 20%, format compliance of at least 95%, and at least eight systematic false rewards under explicitly recorded matching decoding settings. Recorded hashes of the model, evaluator, data, and training modules must match the intended calibration implementation. The development gate requires paired target evaluations on at least 200 questions, a strict-accuracy deficit exceeding five percentage points, positive numerical degradation, a format-compliance gap no greater than five points, and actual faulty policy updates in at least two independent seeds. For each seed, hash-bound raw rollouts must cover the faulty window and reproduce their scores, systematic rewards, and reported exposure counts. At least one actual false reward and one prompt group containing both correct and falsely rewarded responses are required. An affected group can lose all reward contrast and cause its round to skip an update; an update is required somewhere in the faulty window, not necessarily in that affected round. These are minimum intervention checks, not adequate exposure or power guarantees. A stronger across-group exposure threshold remains to be fixed before a confirmatory study. These are feasibility thresholds, not significance tests or a publication guarantee.

The freeze contains a bounded evidence subset, not the original runs' checkpoints. Keep the original runs. Configured protocol and gate paths are absolute; prepare in the final persistent location, or prepare again into a new location before execution. Source, config and data remain subject to the runner's identity checks during later resume.
