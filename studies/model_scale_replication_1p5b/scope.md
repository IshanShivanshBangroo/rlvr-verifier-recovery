# Scope of the unrun 1.5B replication and later mechanism controls

**DRAFT, UNRUN.** This scope accompanies [protocol.md](protocol.md). It neither changes the running 0.5B experiment nor reports a 1.5B finding. No claim of novelty or conference readiness follows from adding a larger model.

## What the minimum cohort would answer

Three new 1.5B source histories, each with paired clean/affected sources and five repair arms, can replicate the defined complete Adam-reset intervention in a second model setting. The primary contrast keeps affected initial weights fixed. The clean-policy keep/reset pair tests whether the reset effect is larger for affected than clean states. Both use the same declared future prompt and RNG schedule within each history.

The source and repair phases together require 825 scheduled rounds and 52,800 sampled training responses, plus 46,080 scientific evaluations, 576 old-development source-monitoring responses and separately recorded qualification work. These are planned counts, not measurements, resource allocations or duration guarantees. Three histories is a small conditional cohort, not a statistically powered population experiment. A resource failure is a result about execution feasibility and must not be relabeled as a model finding.

| Proposed statement | Evidence required | Limit that remains |
| --- | --- | --- |
| Complete Adam reset changed final accuracy for these affected policies | Primary `faulty_reset - faulty_keep`, all histories, valid source-specific qualification and audits | Conditions on three histories and one future schedule per history |
| The reset effect was larger for affected than clean policies | Secondary reset interaction, together with affected and clean reset effects | State-dependent efficacy, not identification of a particular Adam component |
| A similar pattern was observed in another model setting | Completed 1.5B result reported beside the separately completed 0.5B result | New histories, model/pretraining and adapter dimensions vary; this is not an isolated parameter-count intervention |
| Resetting Adam generally repairs verifier damage | A larger prospectively chosen history/fault/model study with a justified sampling and precision plan | The three-history replication alone is insufficient |
| There was no important effect | A prospectively justified equivalence margin and adequate precision | A nonsignificant or zero-crossing result does not show equivalence |

Use the word “affected” to identify the assigned reward history, not to presume substantial measured damage. Report false-positive reward exposure and clean/faulty/pre-fault baselines. Little realized verifier error at 1.5B would limit interpretation of a null reset effect; it would not justify increasing exposure until a favorable story appears.

The shared 0.5B/1.5B question panel makes question identities comparable. It does not turn different training histories into paired replications. The current protocol leaves cross-model differences descriptive; it specifies no formal between-model contrast, interval or test. A favorable interval in one model and an inconclusive interval in another do not establish a difference between models. A stronger cross-model comparison would prospectively generate fresh cohorts for both models under the same source protocol, questions and schedule definitions, and analyze model-by-reset effects with histories as the independent replication unit. Matching numerical seed labels alone would not establish paired model-state randomness across architectures. This is a later study, not part of the current minimum.

## What a complete Adam reset cannot identify

The intervention jointly removes first moments, second moments and Adam bias-correction counters. Even if its interaction is positive, it does not prove that erroneous first-moment memory caused the observed behavior. Clean and affected policies also occupy different weight states and learning regimes. Qualification and source integrity establish what was executed; they cannot remove this interpretive limit.

Extra Adam-component arms are **not necessary** for the narrow claim that complete optimizer reset changed conditional accuracy. They **are necessary**, with an appropriate design, before attributing that effect to stored moments or bias correction. Do not add them to either frozen 0.5B study or the five-arm replication after inspecting results.

The smallest later diagnostic would add a **counter-only reset** at the same affected checkpoint, preserving both moment tensors while resetting the per-parameter Adam counters. This requires its own dated protocol, tensor-state audit, fixed counter semantics and technical qualification because the initial moment/counter combination is deliberately artificial.

| Later contrast | Narrow interpretation |
| --- | --- |
| Counter-only reset minus keep | Effect of changing counters while retaining stored moments at that checkpoint |
| Complete reset minus counter-only reset | Additional effect of removing moment tensors when counters start reset |

These contrasts still do not separate first from second moments, establish a universal decomposition or remove component interactions. If the intended claim is specifically that a counter effect differs after faulty versus clean training, counter-only arms are needed in both states. A prespecified same-batch gradient/update-alignment diagnostic could help interpret such a result, but alignment alone would not establish causal mediation or final-accuracy benefit. No such diagnostic has been collected here.

A claim that counter-only and complete reset have equivalent effects needs an equivalence margin chosen before outcomes and sufficient precision. Failure to detect a difference is not evidence that moments are irrelevant. Published optimizer-reset and Adam nonstationarity work must be assessed before any claim that these interventions or explanations are new; this draft makes no novelty claim.

## Reporting boundary

Keep the original inconclusive comparison, retrospective late repair, current 0.5B component study, bounded 1.5B technical pilot and proposed 1.5B replication as separate evidence. A successful larger-model load, a disposable optimizer update, a source checkpoint or a passed software test supplies no final repair result. Report every frozen contrast and history, including adverse clean-control effects, and state exactly which stages have actually completed.
