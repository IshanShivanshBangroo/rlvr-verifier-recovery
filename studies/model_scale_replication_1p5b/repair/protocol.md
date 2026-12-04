# 1.5B repair execution contract

This implementation is unrun until its private execution receipts exist. It adapts the previously frozen 0.5B five-arm implementation into a separate 1.5B study. It cannot consume the old optimizer states or use a 0.5B qualification receipt. The parent study protocol is copied into each design bundle as `study_protocol.md`; that snapshot is part of the pre-source freeze.

## Fixed design and sources

Model `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, FP32 rank-eight LoRA. New source seeds are 21173, 21271 and 21379. Each has five clean prefix rounds and two sixty-round source forks, clean and faulty. The completed source collector must supply an independent passing audit of all 375 rounds, 24,000 sampled responses and required checkpoints. Its receipt must bind the same pre-source repair-design hash. All histories remain included regardless of damage or reset benefit.

Five repair arms retain or reset complete Adam state at faulty round-65 weights, retain or reset complete Adam state at clean round-65 weights, or start from clean round-5 weights with fresh Adam. All arms use a newly constant scheduler at learning rate0.0001, exact reward, thirty rounds, eight prompts and eight samples per prompt, generation batch4, update microbatch1, and greedy evaluation batch16. No precision or batch fallback is implicit.

The exact held-out panel is shared with the 0.5B state-repair v2 study, with512 addition and512 subtraction questions. It is not a new question replication. Its operand pairs and task IDs must be disjoint from source training, old development monitoring, qualification and demonstration examples. Old training prompt orders are mapped1173→21173,1271→21271,1379→21379 without changing their thirty eight-prompt groups. New generation/update seeds use SHA-256 of `2026120400|history|domain|round`, first four digest bytes as unsigned big endian. The explicit schedules are frozen before source training.

The first freeze contains all design choices, question identities, schedules, code and analysis. The second freeze adds only the fully collected checkpoint hashes, completed source config and source audit. It cannot revise the cohort, schedule or scientific target after outcomes. No generated private input package or checkpoint belongs in the public repository.

## Post-source technical qualification

Load all15 declared source/optimizer compositions. Verify source hashes, base/adapter identities, parameter ordering, optimizer shapes and matching keep/reset weights. Timing uses fixed source21173/faulty_keep. Evaluate the original32 development prompts at greedy batch1 and batch16, retaining64 responses. Require exact text, input/response tokens, truncation, token count, finish reason and scores to agree. This is a finite compatibility check.

The same32 questions are partitioned into four fixed ordered groups of eight. Sample eight responses per prompt. Before each group, seed generation and update separately using the design's `qualification_generation_seeds` and `qualification_update_seeds`, derived with the same master and group indices0–3. Stop after the first actual informative exact-reward update. Log every attempted group and all64–256 sampled responses. No replacement prompts, seed search, synthesized advantages or scientific holdout calls are permitted. If none is informative, retain a failed receipt and stop. Verify exact restoration after a disposable update by deliberately disturbing and reloading trainable tensors, optimizer, scheduler, RNG, cursor and update count. Discard the updated qualification model before research execution.

## Outcomes and conditional uncertainty

Evaluate addition at repair rounds0,10,20,30 and subtraction at0,30, producing46,080 evaluation records. Training produces28,800 responses and450 round records. Keep/reset predictions must agree at round0 before learning. The primary is faulty-reset minus faulty-keep addition accuracy at round30, averaging the three histories. Prespecified secondary contrasts are the clean-control reset interaction, clean-reset minus faulty-reset, and faulty-reset minus rewind-reset. All four contrasts are also reported at baseline, subtraction endpoints and for trapezoidal addition means.

Use the same19,999 paired-question bootstrap and Hoeffding sensitivity calculations as the 0.5B study. The20 contrast,60 per-history and90 accuracy rows are retained. Intervals condition on the three realized 1.5B source histories and fixed future schedules. They are not training-history population intervals or a causal model-size comparison. No pooled six-history inference or favorable-outcome replacement is permitted.

## Completion and recovery

The launcher writes immutable qualification attempts, private snapshots every five rounds, a completed raw manifest, an independent exact scoring audit and a hash-bound analysis. A training-only completed snapshot is insufficient. Final completion additionally verifies the private ZIP's audit, analysis receipt, three CSV tables and all15 final checkpoints against local hashes. The full source archive remains separately retained by source collection. Wall-time pauses resume the unchanged schedule; uncommitted raw suffixes are retained before restoring committed prefixes. One local writer lock does not replace the operator's duty to avoid two Colab runtimes writing the same private backup folder.
