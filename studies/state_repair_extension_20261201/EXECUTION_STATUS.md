# State-component experiment execution status

Observed 1 December 2026, Eastern time.

The original and late-correction experiments remain completed and audited. The new state-component experiment has not yet collected fresh held-out responses.

The existing Colab notebook connected to a Tesla T4. The pinned public model revision was cached successfully. The v1 frozen package was uploaded, checked against SHA-256 `103547268df90b7de027f986846234da8112fa47b2c4e849eb5e51aa9ef19ab5`, copied into the existing project Drive directory, and checked again.

V1 GPU qualification exited successfully. It loaded all fifteen source/optimizer combinations, generated 32 old-development evaluation responses and 64 sampled old-development training responses, performed one discarded optimizer update, and verified full restoration after deliberately disturbing the disposable state. It made zero fresh-holdout calls. The original experiment checkpoints were not modified.

The qualification measured 7.2644 seconds for 32 evaluation responses, 9.2063 seconds for 64 sampled training responses, 4.5367 seconds for the update, and 9.2493 seconds for a checkpoint. Its rough full-run estimate was 17,616.3 seconds, with a 50% planning margin of 26,424.4 seconds. Peak reserved GPU memory was 2,397,044,736 bytes of 15,637,086,208 bytes available.

Before any fresh test responses, a v2 efficiency amendment was frozen to increase evaluation batch size from 16 to 128. Its freeze SHA-256 is `b7dd220649a6daaf459ba96618a28919ef10909bc087646881eb2ec1f7719513`. Training settings, source histories, five arms, question identities, prompt order, random-seed schedules, contrasts, and training budget remain fixed. V1 preparation and qualification are preserved. V2 must pass an old-development batch-compatibility check and record its additional qualification work before the full run starts.

The current poster includes only completed evidence. No new optimizer-reset result has been claimed.
