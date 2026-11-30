# Related work and the research contribution

Updated 30 November 2026, America/New_York. The papers below were reopened during the current review. This is a focused comparison, not an exhaustive priority claim. The earlier review is retained at the end as a dated record.

## The question this project can answer

After a known numerical verifier fault is permanently corrected, does continued training or restoration of the complete last-clean training state give higher independently checked arithmetic accuracy after the same additional rollout rounds?

The potential contribution is empirical evidence about this choice. Rollback is an existing operational response, not a new algorithm introduced here. Numerical verifier faults, corrective feedback and post-corruption persistence have already been studied. The current comparison must therefore be positioned as a controlled extension of that work.

The frozen T4 study uses one small model, one numerical fault rule, one repair time and three training seeds. Its primary uncertainty concerns sampled questions conditional on those trained policy pairs. This supports a case-specific comparison; it does not establish a general recovery law, a validated predictor, or expected performance on another training seed or model. Completion and audit status are maintained in [ACTIVE_T4_STUDY.md](ACTIVE_T4_STUDY.md). This literature review does not certify that the study is complete.

## Closest verified comparisons

| Study | What it establishes | Relation to the current comparison |
|---|---|---|
| Egashira et al., *Delay, Plateau, or Collapse* [1] | Arithmetic RLVR experiments include asymmetric numerical false positives in Section 4.4 and alternating imperfect and exact verification in Section 4.6. Error structure and correction frequency matter. | The numerical fault and access to exact feedback after faulty updates are prior work. Permanent correction versus complete last-clean-state restoration is a narrower operational comparison than periodic verifier alternation. |
| Lu et al., *Online Environment Repair for Coding Agents* [2] | Section 6.3 starts a repair intervention from an already corrupted checkpoint. Training exploitation falls rapidly, while exploitation on unpatched held-out coding environments persists. | Mid-training repair and post-corruption persistence are not unstudied. The present project differs in its arithmetic setting, exact evaluation and direct full-state rollback arm. This November 2026 paper belongs in the final comparison. |
| Shao et al., *Spurious Rewards* [3] | Nonzero random rewards can improve some Qwen models, with substantial dependence on the model and optimization setup. | Active random training is a meaningful control. Their Bernoulli rewards differ from preserving correct rewards while randomly assigning matched false positives. The current online control matches a counterfactual on its own responses, not the realized exposure of another trained arm. |
| Cai et al., *Reinforcement Learning with Verifiable yet Noisy Rewards under Imperfect Verifiers* [4] | Develops learning corrections for a stochastic reward channel. Section 3.1 states class-conditional independence assumptions and discusses content-dependent violations. | Correction during noisy training is established. The present deterministic answer-dependent fault and later checkpoint choice pose a different empirical question. The theory does not guarantee recovery in this experiment. |
| Moya, Thornley and Lin, *Verifier Errors in RLVR* [5] | Shows limits of detecting accepted errors from verifier feedback alone and uses independent correctness audits to correct learning. | Independent checking is a study safeguard, not a new contribution by itself. This project tests a particular checkpoint decision rather than resolving the general feedback limitation. |
| Nikishin et al., *The Primacy Bias in Deep Reinforcement Learning* [6] | Studies persistent effects of early experience and periodic partial agent resets. | Partial reinitialization differs from restoring a historical model, optimizer, scheduler, random state and data cursor. The paper motivates attention to training history; it does not establish the mechanism behind any effect observed here. |

No direct comparison of the same full-state strategies was identified in these papers. That statement is limited to the inspected work. Do not claim the first study of recovery, repair, numerical faults, independent audits, or rollback in RLVR.

## Interpretation required by the design

Full-state rollback restores random state and data order as well as model and optimizer state. Under exact replay, rollback at external round 65 should match clean training at round 35. Checking that identity validates the implementation. It is not an additional finding that rollback recovers better than continuation.

The two strategies retain different training histories. Their equal post-discovery rollout rounds do not equalize token counts, optimizer updates, wall time or cumulative useful experience. The endpoint comparison estimates the effect of choosing the complete strategy. An explanation involving weights alone, optimizer state alone or replayed examples requires separate ablations.

A clean-minus-faulty accuracy gap can arise because faulty training improves less, even when it does not lose pre-fault competence. Claims of capability regression therefore require the independent pre-fault measurements as well as the clean comparator. Recovery time is subject to the frozen discovery gate. A failed gate must not be bypassed by choosing another metric or a favorable checkpoint.

## Suggested final positioning

We provide a reproducible controlled comparison of continuation and complete-state rollback after a systematic numerical verifier fault. The evaluation separates clean-control gaps from loss of pre-fault competence, retains a random-error control, and reports conditional question uncertainty and actual resource use. Conclusions apply to the tested model, error rule and training schedule.

This statement describes the intended contribution. It must be paired with the actual completed results and limitations, once verified. A null result is retained. A broader recovery rule would require separately specified replication across settings and independent evaluation of the rule.

## Current primary sources

1. Egashira et al. 2026. *Delay, Plateau, or Collapse: Evaluating the Impact of Systematic Verification Error on RLVR*. [Full text, v2](https://arxiv.org/html/2605.02909v2). See Sections 4.4 and 4.6.
2. Lu et al. 2026. *Online Environment Repair for Coding Agents*. Submitted 24 November 2026. [Full text, v1](https://arxiv.org/html/2611.32037v1). See Section 6.3 and Table 3.
3. Shao et al. 2026. *Spurious Rewards: Rethinking Training Signals in RLVR*. [Full text, v2](https://arxiv.org/html/2506.10947v2). See Section 2.2 and Appendix B.
4. Cai et al. 2026 revision. *Reinforcement Learning with Verifiable yet Noisy Rewards under Imperfect Verifiers*. [Full text, v5](https://arxiv.org/html/2510.00915v5). See Section 3.1.
5. Moya, Thornley and Lin. 2026. *Verifier Errors in RLVR: Reward Hacking, Limits of Feedback, and Selective Control*. [Author full text](https://www.elliott-thornley.com/src/writing/verifier-errors-rlvr/), [arXiv record](https://arxiv.org/abs/2609.35677).
6. Nikishin et al. 2022. *The Primacy Bias in Deep Reinforcement Learning*. ICML. [Primary paper](https://proceedings.mlr.press/v162/nikishin22a/nikishin22a.pdf).

## Preserved earlier review

The following is the earlier literature record. Its access dates, model plans and implementation-stage statements describe that review, not current run status. Its numbered references belong to that record only. The current framing above supersedes any broader interpretation of its novelty language.

## Related work and the remaining question

Literature check updated 30 November 2026 (UTC; 29 November in America/New_York). This note separates findings in prior papers from experiments in this repository. It is a focused search, not evidence that no other study exists.

The project asks whether continuing from an affected policy or restoring its last clean training state gives better recovery after a systematic verifier error is permanently removed. The comparison includes retained performance on an independently evaluated task that never receives training rewards.

### Closest studies

| Study | Relevant evidence | Relation to this project |
| --- | --- | --- |
| Egashira et al., *Delay, Plateau, or Collapse* [1] | Controlled arithmetic experiments show that the pattern of false positives matters alongside their frequency. The same broad class of error can lead to slower learning, a plateau, or declining correctness. | The starting point for the numerical fault and the distinction between observed reward and exact correctness. Our small-model runner is a separate implementation, not a reproduction of the complete upstream training setup. |
| Moya, Thornley, and Lin, *Verifier Errors in RLVR* [2] | Correctness audits supply information absent from verifier feedback alone. Their projected audit correction reduces accepted errors while increasing correctness in the tested settings. | Useful evidence that extra correctness feedback can help. Their language-model comparison starts methods from shared supervised checkpoints; it does not compare permanent exact repair with restoration of a pre-fault training state. |
| Qin et al., *Learning to Solve, Forgetting to Retain* [3] | The indexed primary abstract reports loss of previously solved problems, a retention review method, and a connection between repair cost and review delay. The full text was not accessible in this check. | Motivates a frozen reliable set and per-problem retention records. A detailed comparison of its interventions with checkpoint rollback remains pending full-text access. |
| Wei et al., *Verifier-Induced Support Reshaping* [4] | Sequential training with different verification objectives can reduce repeated-sampling success and leave little reward variation for later training. | Motivates recording mixed-reward groups and separating observed failure to recover from a claim that a capability is gone permanently. Their objective changes do not establish the effect of our numerical verifier error. |
| Lu et al., *Online Environment Repair for Coding Agents* [5] | Repairing exploited environments during coding RL can suppress reward hacking. A rescue experiment also begins from a checkpoint already exhibiting reward hacking and measures what remains after intervention. | Directly overlaps the broad recovery question. A possible narrower study compares permanent exact repair with full-state rollback, using independent training seeds and retained arithmetic performance under a declared recovery budget. This is a research question, not an established novelty claim. |

Egashira et al.'s current conference PDF is directly accessible and identifies COLM 2026 on its first page. Its discussion already links reward saturation to a lost learning signal, and its experiments study systematic-error patterns across model families. Our observed zero advantages in all-rewarded groups therefore provide a useful diagnostic example, rather than a new general mechanism [1].

The result in Lu et al. matters for the final framing. In its Mid-Extinction experiment, training-pool hacking falls from 88.3% to zero within two steps after intervention, while substantial exploitation remains on the unpatched held-out software tasks. The experiment uses 80 rescue steps. Section 6 and Table 3 report this rescue comparison; the appendix specifies seed 42 for its RL runs. The listed conditions do not include a rollback arm. We therefore cannot describe post-repair persistence as wholly unstudied. We can ask whether a clean checkpoint offers a better recovery path in our controlled setting. These are the authors' results, not results produced by this repository [5]. This limited literature check does not establish that no other work compares repair with rollback.

Moya et al. also provides a small-compute precedent. Its language-model experiment uses Qwen2-0.5B with LoRA, two prompts and eight responses per prompt, 20 RL rounds, and five seeds. Its supervised initialization creates both correct and exploitable response modes. That setup is different from our pretrained arithmetic policy and does not guarantee that a short arithmetic run will expose an informative deficit [2].

### Method choices

The group-relative comparison follows the idea introduced in DeepSeekMath [6]. Our implementation uses one fresh on-policy batch per update, a fixed KL coefficient of zero, and response-length-normalized token log probabilities. It does not reproduce every element of the original GRPO system, DAPO, or the upstream verifier-noise experiments. Length normalization can matter, as discussed by Liu et al. [7], so this objective must stay fixed across the comparison.

The current model list uses pinned public Qwen2.5-Instruct and SmolLM2-Instruct checkpoints [8, 9]. Multiple sizes of Qwen are useful for continuity with the midterm but do not constitute independent model families. The smallest SmolLM2 model can check execution; it becomes a research model only if it passes the same competence and fault-exposure checks as the others. Open weights do not imply free hosted compute or useful arithmetic accuracy.

### Claims that remain open

- Does the numerical fault cause an actual decline in previously demonstrated competence, a gap in further learning, or neither?
- After exact verification is restored, does continuation close the gap within the observed budget?
- Does full-state rollback yield a better endpoint after the same number of post-discovery rollout rounds? Token and elapsed-time costs must be reported separately.
- Does a measured deficit appear on the neighboring task, and does it persist there?
- Are the directions consistent across independent training seeds and a second model family?

The evidence may support a positive effect, a null effect, or an inconclusive comparison. No particular outcome or publication result is assured. Any novelty statement in the final report should describe the comparison actually completed and acknowledge the recent repair experiments above.

### Sources

1. Kazuki Egashira, Mark Vero, Jasper Dekoninck, Florian E. Dorner, Robin Staab, and Martin Vechev. 2026. *Delay, Plateau, or Collapse: Evaluating the Impact of Systematic Verification Error on RLVR*. COLM 2026. [arXiv:2605.02909](https://arxiv.org/abs/2605.02909), [conference PDF, v2 checked](https://arxiv.org/pdf/2605.02909), [official publication page](https://www.sri.inf.ethz.ch/publications/egashira2026delay), [earlier author-hosted paper](https://files.sri.inf.ethz.ch/website/papers/egashira2026delay.pdf), and [code](https://github.com/eth-sri/llm-verifier-noise). See Section 3 for reward saturation and Section 4 for the controlled experiments.
2. Christian Moya, Elliott Thornley, and Guang Lin. 2026. *Verifier Errors in RLVR: Reward Hacking, Limits of Feedback, and Selective Control*. [arXiv:2609.35677](https://arxiv.org/abs/2609.35677), [primary PDF, v1 checked](https://arxiv.org/pdf/2609.35677). Language-model settings and comparisons are in Appendix D.3.
3. Chuanyu Qin, Chenxu Yang, Qingyi Si, Naibin Gu, Peng Fu, and Zheng Lin. 2026. *Learning to Solve, Forgetting to Retain: Correct-Set Turnover in RLVR*. [arXiv:2606.03087](https://arxiv.org/abs/2606.03087). Bibliographic details and the limited summary above were checked against the indexed primary abstract; the PDF was inaccessible.
4. Shaohang Wei, Zikun Su, Feifan Song, Wen Luo, Wei Li, Guangyue Peng, and Houfeng Wang. 2026. *Verifier-Induced Support Reshaping in On-Policy Optimization*. [arXiv:2608.00220](https://arxiv.org/abs/2608.00220), [primary PDF, v2 checked](https://arxiv.org/pdf/2608.00220). Sequential training and its limits are discussed in Section 4.2.
5. Sheng Lu, Rui Mao, Zewei Chen, Chihua Ying, Beiduo Chen, Dingxin Hu, and Tinghao Yu. 2026. *Online Environment Repair for Coding Agents*. [arXiv:2611.32037](https://arxiv.org/abs/2611.32037), [primary PDF v1](https://arxiv.org/pdf/2611.32037v1). See the Mid-Extinction comparison in Section 6, Table 3, and the complete settings in the appendix.
6. Zhihong Shao et al. 2024. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300), [primary PDF v3](https://arxiv.org/pdf/2402.03300v3).
7. Zichen Liu et al. 2025. *Understanding R1-Zero-Like Training: A Critical Perspective*. COLM 2025. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783), [conference PDF v2](https://arxiv.org/pdf/2503.20783v2).
8. Qwen. *Qwen2.5-0.5B-Instruct* and *Qwen2.5-1.5B-Instruct*. [0.5B model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [1.5B model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Exact revisions used by this project are in `configs/models.lock.json`.
9. HuggingFaceTB. *SmolLM2-Instruct*. [135M model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), [360M model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct). Exact revisions used by this project are in `configs/models.lock.json`.

Access record, 30 November 2026 UTC (29 November in America/New_York): titles and listed authors matched the accessible primary records. Egashira v2, Moya v1, Wei v2, Lu v1, DeepSeekMath v3 and Liu v2 were checked in their primary PDFs, including the cited settings and findings. Egashira's 25-page v2 PDF now loads directly from arXiv, and its first-page conference header confirms COLM 2026; this supersedes the earlier access limitation. Lu's 15-page v1 PDF was rechecked for the rescue comparison in Section 6 and Table 3 and the seed setting in the appendix. All four linked model cards were accessible in the earlier check. Qin's primary abstract was available through the search index, but direct abstract, PDF and HTML requests failed in that check. Its entry remains limited to abstract-level claims. These access limits are not evidence that a work or revision is incorrect.
