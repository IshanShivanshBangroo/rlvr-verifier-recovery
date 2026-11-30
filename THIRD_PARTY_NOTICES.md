# Third-party notices

## GSM8K

The historical pilot under `results/midterm_20261023/` includes sampled GSM8K questions and reference answers. Copies also occur within the preserved pilot ZIP and saved response and audit records. These copied dataset materials are distributed under the upstream MIT license, reproduced in [licenses/GSM8K_LICENSE.txt](licenses/GSM8K_LICENSE.txt) with its original copyright notice.

- Dataset source: https://huggingface.co/datasets/openai/gsm8k
- Dataset revision used by the pilot: `740312add88f781978c0658806c59bc2815b9866`, as recorded in `results/midterm_20261023/source_lock.json`.
- Upstream repository: https://github.com/openai/grade-school-math
- Upstream license: https://github.com/openai/grade-school-math/blob/master/LICENSE
- Source paper: Karl Cobbe et al. (2021), *Training Verifiers to Solve Math Word Problems*, https://arxiv.org/abs/2110.14168.

The upstream license applies to the copied GSM8K material. This notice does not assign a license to this project's original code or other artifacts. It adds attribution without changing the preserved data, recorded hashes or experiment results.

## Qwen2.5-0.5B-Instruct

The qualification study uses `Qwen/Qwen2.5-0.5B-Instruct` at the immutable revision below. That revision is distributed under the Apache License, Version 2.0. The exact upstream license, including `Copyright 2024 Alibaba Cloud`, is reproduced in [licenses/QWEN2_5_LICENSE.txt](licenses/QWEN2_5_LICENSE.txt).

- Model revision: `7ae557604adf67be50417f59c2c2f167def9a775`.
- Pinned model source: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775
- Pinned license source: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE
- SHA-256 of the unchanged 11,343-byte license copy: `832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e`.

Project modifications: the study trains LoRA adapter parameters on this pinned base. Its compact checkpoint files save the trained adapter parameters, model buffers and configuration, adapter configuration, and optimizer, scheduler, random-number-generator and progress state. These files are project-produced modified model/training-state artifacts. The frozen base parameters are loaded separately from the pinned upstream model; their digest is recorded and checked when restoring a compact checkpoint.

Checkpoint files are excluded from this source repository. Any separately delivered adapter or checkpoint package must include `licenses/QWEN2_5_LICENSE.txt` and this provenance notice alongside its run configuration and checkpoint manifest, so recipients can identify the upstream base and the project modifications. No separate upstream `NOTICE` file appears in the pinned model repository.

This section records the upstream model's license and attribution. It does not assign a license to this project's original code or create an additional license grant for project-produced artifacts. The model license copy remains unchanged.
