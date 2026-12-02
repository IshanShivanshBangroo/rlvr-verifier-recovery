# Prospective state-repair extension

This is a separately frozen five-arm experiment testing whether clearing Adam state helps after verifier correction while retaining policy weights. **No results from this extension are included in this publication.**

- [Frozen protocol](prepared_v2/source_bundle/protocol.md)
- [Scientific question and publication limits](PUBLICATION_ASSESSMENT.md)
- [Research assessment and poster rationale](RESEARCH_ASSESSMENT.md)
- [Recorded execution status](EXECUTION_STATUS.md)
- [Preserved version 1 freeze](prepared_v1/FREEZE.json)
- [Runnable Colab instructions](prepared_v2/source_bundle/README.md)
- [Configuration](prepared_v2/study_config.json) and [freeze record](prepared_v2/FREEZE.json)
- [Independent audit software-test receipt](software_checks/audit_test_receipt.json)

The five arms are `faulty_keep`, `faulty_reset`, `clean_keep`, `clean_reset`, and `rewind_reset`. All use exact rewards, a shared prospective prompt schedule, paired per-round generation/update seeds, a constant learning rate and 30 new rounds. The primary endpoint is final addition accuracy for `faulty_reset` minus `faulty_keep`. All three original histories are retained.

Both version 1 and version 2 prepared packages are included byte for byte. Version 2 changes evaluation batching from 16 to 128 before any fresh-held-out response; its protocol records all prior qualification work. Version 1 remains preserved. It contains 512 addition plus 512 subtraction held-out questions, excludes 10,799 recorded earlier operand pairs, and specifies 450 rounds, 28,800 training responses and 46,080 evaluation responses. Large original checkpoints remain in the existing completed archive, whose identity is checked before extraction.

The current upload bundle `state_repair_extension_20261201_v2.zip` is 161,512 bytes with SHA-256 `3408d85cde4d2c4ad1e0116d4589853fb907047039c5e0dec8574c97b059505b`. Its freeze SHA-256 is `b7dd220649a6daaf459ba96618a28919ef10909bc087646881eb2ec1f7719513`. The preserved version 1 bundle is 160,652 bytes with SHA-256 `103547268df90b7de027f986846234da8112fa47b2c4e849eb5e51aa9ef19ab5`. The bundle and its prospective inputs were preserved before qualification; rebuilding a ZIP may change its container bytes, so the per-file manifest and freeze are the canonical content checks.

Qualification uses only old development prompts, must execute an actual disposable optimizer update, and must verify complete checkpoint restoration. It runs separately from the full study and reports timing before execution. The full run saves atomic persistent backups at each committed checkpoint. Independent raw scoring and coverage checks must pass before the analyzer accepts a completed run.

Source files under `prepared/core_bundle` match the previously audited original core byte for byte. The new code changes orchestration and state initialization; it reuses the original model loader, sampling, numerical scorer and update objective. The package's software tests use synthetic fixtures and are not experimental observations.
