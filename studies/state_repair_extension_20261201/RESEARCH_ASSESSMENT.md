# Research assessment and poster rationale

The existing results support a bounded empirical finding. They do not yet justify calling this a strong main-track conference paper. The revised poster should present the finding clearly and keep the publication limits visible.

## The question and the contribution

After a known verifier fault is corrected, which training state should be resumed? Keeping the affected state preserves training progress but also retains changes caused by incorrect rewards. Restoring the last clean state removes those changes but discards later training. The completed study compares these choices using both the observed recovery trajectory and final exact accuracy under a fixed additional-round budget.

This is an operational state-selection question. It is more specific than showing that faulty rewards can reduce correctness, which is already established. It is not a claim that rollback, optimizer resets, or an early-versus-final accuracy tradeoff are new inventions.

## What the completed evidence establishes

The original correction at round 35 produced a rollback-minus-continuation difference of +0.146 percentage points. Its question-bootstrap interval crossed zero, and the prespecified damage gate failed. That experiment cannot support a recovery-time claim.

The later follow-up used the same three histories after longer exposure to the fault. Intervention timing was selected after the original comparison; the follow-up protocol was then frozen before its fresh held-out responses. All three fresh clean-minus-faulty gaps exceeded five points.

After 30 further rounds, continuation averaged 92.529% exact addition accuracy and full rollback averaged 90.902%. The paired difference was -1.628 percentage points for rollback minus continuation. The 95% question-bootstrap interval was [-2.246, -1.025]; the conservative Hoeffding interval was [-7.630, +4.374]. Both condition on the selected histories. Neither estimates variation across new training histories.

Rollback satisfied the three-check recovery rule earlier. Its round-zero measurement is after restoration, so this includes an immediate benefit from returning to a cleaner policy. Continuation had higher final accuracy in all three histories. All repaired branches were no more than five points below simultaneous clean accuracy at the final check, even where there were too few qualifying checks to confirm the three-check rule.

The result is therefore a measured recovery-versus-endpoint tradeoff in these histories. It is not evidence that continuation is always preferable, that rollback permanently solves the problem, or that either strategy is equivalent to clean training.

## The unresolved explanation

Full rollback simultaneously changes policy weights, Adam moments and step counters, scheduler state, random state, and training-data position. The original training pool has 512 prompts. The next 240 prompts after rollback and continuation overlap on 208 prompts but differ in 32 prompts each and in their ordering. The existing strategy comparison cannot identify which component produces the outcome.

The new prospective extension tests an optimizer reset while keeping affected weights, with clean-policy reset controls and an early-weight comparison. Every arm within a history receives the same future prompt order, per-round random-seed schedule, learning rate, and exact reward rule. This can improve interpretation of the existing result. It remains conditional on the same three source histories.

## Publication requirements still outstanding

A stronger paper needs an independently frozen replication on new training histories, a prospectively chosen second verifier fault, and a second model or a clearly justified broader task. Faults and models should be chosen for scientific coverage before results are observed. More held-out questions, more charts, or more audit records do not replace these replications.

The component experiment must be completed and independently scored before its outcomes enter the poster. A null or adverse reset result is still reportable. The primary endpoint must remain primary even if a secondary outcome looks more favorable.

## Poster standard and exact visual reference

The user-attached `RLVR_Research_Poster_2026-12-01.pdf` is the visual reference. Preserve its title, navy header, white body, Noto Sans typography, Penn State mark, narrow methods column, broad evidence area, and the heading “Research question.” State the specific gap inside that section.

Two actual conference-hosted posters coauthored by Jinghui Chen were inspected: [TruthFlow at ICML 2025](https://icml.cc/virtual/2025/poster/46324) and [AltLoRA at NeurIPS 2025](https://neurips.cc/virtual/2025/poster/119533). They connect a stated limitation to a method and a direct empirical comparison. They do not establish his preferred template or a grading guarantee.

The revised poster uses one three-history trajectory display, one compact paired endpoint comparison, and a training/evaluation diagram. Recovery status is explained in text. The discordant-pair breakdown, reward diagnostic, compute details, and remaining figures belong in the supporting package. PCA, hexbin, Sankey, treemap, and similar displays do not answer the study's question with the present data structure.

## Primary literature defining the scope

- Egashira et al. (2026). [Delay, Plateau, or Collapse](https://arxiv.org/abs/2605.02909). Systematic verifier errors and RLVR outcomes.
- Moya, Thornley, and Lin (2026). [Verifier Errors in RLVR](https://www.elliott-thornley.com/src/writing/verifier-errors-rlvr/). Limits of verifier-only feedback and audit-based selective correction.
- Lu et al. (2026). [Online Environment Repair for Coding Agents](https://arxiv.org/abs/2611.32037). Environment repair and checkpoint rescue.
- Asadi, Fakoor, and Sabach (2023). [Resetting the Optimizer in Deep RL](https://papers.nips.cc/paper_files/paper/2023/hash/e4bf5c3245fd92a4554a16af9803b757-Abstract-Conference.html). Optimizer resets are an existing intervention.
- Ellis et al. (2024). [Adam on Local Time](https://proceedings.neurips.cc/paper_files/paper/2024/file/f2733d3b0dde1d74995f35a9cf442d38-Paper-Conference.pdf). Optimizer moments and bias-correction age have distinct roles under changing objectives.

The recovered course instructions support novelty, a defined weakness in existing approaches, and advancement of understanding. No detailed poster point rubric or evidence supporting a guaranteed score was recovered.
