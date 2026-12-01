# Publication and claim review

Reviewed 1 December 2026 against the retained manuscript, the completed run report, the frozen endpoint tables, and current primary literature. This review changes no scientific records or protocol. It assesses the complete study as a bounded empirical paper, not a claim of guaranteed publication.

## Overall assessment

The study can support a complete technical paper with an explicit negative primary comparison, a substantial exploratory late-fault deficit, and a separate inference measurement audit. The strongest defensible account is that early discovery gaps were smaller than development suggested, continued faulty training subsequently produced a sizable addition deficit, and the fixed-endpoint comparison did not resolve an advantage for full-state rollback over correction with continuation. These are concrete results. They do not establish equivalence, recovery time, a new optimization method, or a general effect across model families.

The main remaining writing work is integration, not missing execution. The source manuscript inspected at the start of this review still described the fresh study as incomplete. A separate agent is updating it from the verified completion evidence. That historical status must not remain in the final abstract, research question, methods, results, limitations, conclusion or provenance appendix.

## Important supporting result already present

The frozen table `verified_analysis/report/all_joint_endpoint_comparisons.csv` reports never-corrected minus clean addition accuracy at external round 65 as -9.391276 percentage points, with conditional question-bootstrap 95% interval [-11.002604, -7.779948] and conservative Hoeffding sensitivity interval [-15.393293, -3.389259]. Mean strict accuracies are 81.591797% and 90.983073%. This comparison is explicitly classified as exploratory supporting evidence. It is useful because the round-35 discovery gaps were only 2.197266, 1.171875 and 1.708984 points. An early small gap does not imply that continued fault exposure remains harmless at later observations.

Report this result alongside the original primary comparison. Do not promote it to a replacement primary endpoint or state a multiplicity-adjusted significance claim. The table is conditional on the three fixed training seeds. No new model call is needed to report it.

The primary rollback-minus-continuation result remains +0.146484 points, with 95% conditional question-bootstrap interval [-0.455729, +0.748698] and Hoeffding interval [-5.855533, +6.148502]. A zero-crossing interval does not establish equal performance. Recovery time is not assessed because the frozen discovery eligibility criterion failed. Later deterioration in the never-corrected branch must not retroactively redefine that gate or repair time.

## Verified literature and novelty boundaries

All four recent references checked below exist, and their main claims match the manuscript's cautious discussion. No fabricated citation was identified in this check.

| Primary source | Verified finding relevant here | Boundary for this paper |
| --- | --- | --- |
| Egashira et al., *Delay, Plateau, or Collapse*, arXiv:2605.02909v2, sections 4.4 and 4.6 | Studies asymmetric numerical false positives and alternating imperfect/oracle verification. The authors' ETH page identifies COLM 2026. | Do not claim first systematic numerical-fault experiment or first corrective-feedback experiment. The present full-state strategy comparison and measurement audit are narrower. |
| Cai et al., *Reinforcement Learning with Verifiable yet Noisy Rewards under Imperfect Verifiers*, arXiv:2510.00915v5, section 3.1 | Correction results assume instance-independent class-conditional rates and conditional independence. The paper explicitly discusses violations under content-dependent faults. | Do not imply its unbiased-correction guarantees automatically apply to the deterministic answer-dependent fault here. |
| Moya, Thornley and Lin, *Verifier Errors in RLVR*, arXiv:2609.35677 and the author's complete paper page | Establishes information limits from verifier feedback alone and studies correctness audits with selective correction. | Independent exact scoring is a necessary methodological control here, not a new discovery or a universal guarantee from hashes. |
| Lu et al., *Online Environment Repair for Coding Agents*, arXiv:2611.32037v1, section 6.3 | Includes intervention from a corrupted checkpoint, partial recovery, and remaining held-out exploitation. | Do not claim first post-corruption repair or persistence study. Coding-environment repair differs from permanent arithmetic verifier correction and historical full-state restoration. |
| Shao et al., *Spurious Rewards*, ICML 2026, PMLR 306, pp. 110167-110207 | Reports model-dependent effects of spurious rewards and a clipping-related explanation in its GRPO setting. | Retain the active random control, but do not import the clipping explanation into this single-update implementation as an established mechanism. The formal publication can replace the preprint-only reference. |
| Nikishin et al., *The Primacy Bias in Deep Reinforcement Learning*, ICML 2022, PMLR 162, pp. 16828-16847 | Studies partial resets in non-language deep RL. | Partial reinitialization is not the same intervention as restoring complete historical state. |

Primary URLs inspected

- https://arxiv.org/html/2605.02909v2
- https://www.sri.inf.ethz.ch/publications/egashira2026delay
- https://arxiv.org/html/2510.00915v5
- https://www.elliott-thornley.com/src/writing/verifier-errors-rlvr/
- https://arxiv.org/html/2611.32037v1
- https://proceedings.mlr.press/v306/shao26d.html
- https://proceedings.mlr.press/v162/nikishin22a.html

## Publication-critical boundaries

1. Training replication is one model with three fresh seeds, in addition to two development seeds. Sixteen inference implementations are not sixteen trained recovery replications or sixteen independent model families. Preserve this distinction in title, abstract, tables and public descriptions.
2. The fixed three-seed question bootstrap estimates question uncertainty conditional on saved policies. Neither 61,440 endpoint response records nor 440,805 audited records is the number of independent training replications.
3. All seeds and branches remain in the report. The failed discovery gate and a failed random-control exposure diagnostic are final observed outcomes. They cannot be removed because they weaken the preferred interpretation.
4. Full-state rollback changes several coupled components and retained training depth. Exact replay validates the intervention, but is not an independent accuracy gain or an ablation attributing causation to weights, optimizer or random state alone.
5. Equal post-discovery rounds are not equal tokens, actual optimizer updates or wall time. Retain measured resource counts and avoid a cost-optimality claim.
6. Hosted inference endpoints have opaque revisions and defaults. The 80-question, one-response protocol is a small conditional measurement, not a broad reasoning benchmark or permanent model ranking. Expose formatting, completion and false-credit denominators.
7. The parser and provider-setting studies are post-hoc diagnostics. Retain their original request/scoring records and do not silently replace the main results with their more favorable settings.
8. The current private repository is reproducible to authorized readers, but the paper must not say that code or raw data are publicly released. A later publication submission may need a reviewer-accessible package. Do not change repository visibility merely to satisfy a claim.

## Smallest useful completion actions

Integrate the frozen endpoint, all seed-specific effects, discovery and pre-fault contrasts, the late never-corrected deficit, actual resources, and provenance. Include a compact completed-study table and figures sourced directly from retained CSV files. Preserve the original manuscript as a dated version. Re-render and inspect every page, then check each numerical assertion against its table.

The existing sixteen implementations already exceed fifteen. Additional inference endpoints can broaden static exposure coverage, but cannot resolve the primary training uncertainty or failed recovery gate. If more calls are undertaken, fix the roster, prompts, task identities, resource limits and analysis before collection; retain every response and report the extension separately. Repeated calls chosen to obtain a favorable result would weaken the study. Free availability alone is not a scientific selection rule.

A useful optional saved-output diagnostic is the fraction of eligible wrong answers accepted by the fault, with its denominator reported for every implementation. This separates exposure among actual opportunities from the main per-question false-credit rate. It must remain descriptive because eligibility varies with each implementation. It is not needed to invent a positive primary result or to call the bounded paper complete.

The final paper may honestly report a completed experiment with limited scope. Scientific limitations remain even after every authorized analysis and deliverable is complete. No evidence in this review supports promising publication acceptance, a particular venue, or a course grade.
