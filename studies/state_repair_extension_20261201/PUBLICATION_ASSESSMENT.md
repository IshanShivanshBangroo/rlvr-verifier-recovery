# Prospective extension: scientific scope

This package declares a separate five-arm experiment before new held-out responses. It contains a protocol, runnable implementation, frozen inputs and software checks. It contains no extension results and makes no claim that GPU qualification, training or scientific validation has completed.

## Concrete question

After correcting a systematic verifier error, does resetting Adam state improve final accuracy without discarding the affected policy weights? The prior comparison restored weights, optimizer, scheduler, random state and training-data position together. It could not isolate this intervention.

The primary contrast is faulty round-65 weights with a fresh optimizer minus the same weights with their retained optimizer, after 30 new rollout rounds. Clean round-65 keep/reset controls distinguish a fault-associated reset effect from an ordinary restart effect. A round-5 weight rewind with a fresh optimizer provides a separate operational weight-source comparison. All arms share the same future training prompt IDs/order and paired generation/update RNG schedules. The learning rate is constant in every arm. The intervention clears both Adam moments and its bias-correction counters; it does not isolate momentum alone.

## Novelty boundary

Resetting an optimizer is an established intervention. [Asadi, Fakoor and Sabach (NeurIPS 2023)](https://papers.nips.cc/paper_files/paper/2023/hash/e4bf5c3245fd92a4554a16af9803b757-Abstract-Conference.html) study optimizer resets in deep RL. [Ellis et al. (NeurIPS 2024)](https://papers.nips.cc/paper_files/paper/2024/hash/f2733d3b0dde1d74995f35a9cf442d38-Abstract-Conference.html) study Adam under nonstationarity and propose relative Adam timesteps. This study tests an existing intervention after verifier correction; it does not introduce a new optimizer or claim priority for optimizer reset.

The useful potential evidence is whether optimizer-state retention matters in this controlled RLVR recovery setting, and whether the result differs for an affected policy and a clean policy at the same training-round depth. A benefit, null effect or harm is admissible. The protocol does not stop or select arms based on favorable outcomes.

## Limits that remain

The study reuses the same three selected source histories, one small model and one arithmetic false-positive fault. New continuations and 512 fresh questions per task are not new training-history replications. Conditional bootstrap intervals preserve the shared question identity across every history and arm; the wider Hoeffding intervals are also required. The experiment does not establish general superiority, population uncertainty across training histories, equal compute, or a specific neural mechanism.

The fifth arm is a weight rewind with a fresh optimizer and common future schedule. It is not the prior full-state rollback. Any apparent improvement caused by discarding prior training must be interpreted with its different retained training depth. The clean/faulty weight comparison controls round count but still compares the effects of different reward histories.

A stronger publication would require separately frozen replication on fresh training histories and prospectively chosen additional models or verifier faults. An opposite-direction arithmetic error alone would test directional specificity, not broad task generality. Those extensions should be chosen before inspecting this experiment's outcomes.

The completed course poster remains a report of the already audited studies. This prospective package adds no results to that poster. Its existence and software checks do not by themselves establish publication readiness.
