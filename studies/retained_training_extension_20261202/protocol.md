# Retained training, spread and repair prediction

2 December 2026. This is a separate execution protocol, frozen when preparation binds its source, inputs and configuration. It was designed after the completed original and late-repair outcomes were known. It contains no new scientific result. Preserve the completed evidence, submitted poster and optimizer-reset v2 freeze. Report all planned outcomes, including null and adverse results.

## Questions and interpretation

After a verifier bug is fixed, does restoring the old checkpoint still finish worse when it reaches the same retained rollout depth? Does the fault affect other arithmetic tasks? Can measurements available at discovery predict which repair choice finishes better?

This helps a team that discovers a verifier bug during a run and must choose between continuing and restarting from a clean checkpoint. Equal future rounds and equal retained rounds answer different operational questions. Equal retained rounds give rollback more future work, and do not equalize successful optimizer updates, tokens or time. Only the separate same-weight keep/reset comparisons isolate the complete optimizer-reset intervention. None of these experiments guarantees a publishable favorable finding.

## Saved clean35 reference

The original archive contains clean round35 checkpoints for histories1173,1271,1379. Evaluate these on the2048 addition questions used in the completed late study, giving6144 new greedy responses. These questions were unseen during training but the earlier branch outcomes are already known. This is a post-hoc control evaluation, not a prospective re-test of the original finding.

Use the existing pinned Qwen2.5-0.5B-Instruct revision7ae557604adf67be50417f59c2c2f167def9a775, FP32 rank-eight adapter, prompt, parser and generation settings. Record checkpoint/base/runtime identities, raw outputs, token IDs and truncation. Independently rescore all responses. Check whether clean35 and rollback35 have identical trainable tensors if practical; do not present identical states as independent evidence.

Report `continuation95 − rollback35 = (continuation95 − clean95) + (clean95 − clean35) + (clean35 − rollback35)`. This exact identity makes the clean learning-curve contribution visible, but it is not causal mediation. Different prompt schedules, random streams and optimizer histories remain relevant.

## Matched retained-round continuation

Use the same three selected old histories. They are not new independent replications. Restore each completed late-study rollback final checkpoint, which retains35 rollout rounds and has cursor280. Keep its policy, Adam state, scheduler and cursor. Train exactly60 further correct-reward rollout rounds to reach retained depth95. The original training pool has512 prompts; use the original cyclic cursor rule, eight prompts and eight sampled responses per round, a32-token cap, generation batch4 and update microbatch1. Count zero-advantage rounds even when no update occurs.

Use new explicit per-history/per-round generation and update seeds, frozen in the schedule. This is a separately dated continuation, not an exact replay of an unobserved historical run. Save immutable checkpoints at retained rounds35,45,55,65,75,85,95 and resumable commits every five new rounds. There are180 new rounds and11520 sampled training responses.

Evaluate the 21 resulting checkpoints and the six unchanged clean95/continuation95 comparators on the six-task spread panel, giving 20,736 responses. Separately evaluate a new frozen 2,048-question addition set at the nine final policies: rollback95, continuation95 and clean95 for each history. This adds 18,432 responses, for 39,168 in the attached matched evaluation. The primary contrast is rollback95 minus continuation95 on this separate addition set; clean95 is a reference. The new set excludes prior training, evaluation and the frozen predictor pools. This sample-size amendment is fixed before any new model responses, because the earlier 128-question spread panel had inadequate precision for the primary comparison. It does not add independent training histories. Report conditional paired question uncertainty and each history, never a training-population conclusion from these three selected histories. Do not change the set after observing outcomes.

Report actual updates, generated tokens and time alongside retained rounds. A completed training manifest means training completed and evaluation remains pending. Scientific interpretation requires the completed independently rescored training and evaluation receipts.

## Expanded saved-checkpoint panel

Freeze128 questions for each of six tasks: decimal addition, decimal subtraction, decimal multiplication, two-step addition/subtraction, larger of two decimals and decimal copying. Addition is the target; the remaining tasks are secondary. Multiplication uses exact four-decimal answers. Copying is a numeral/format control. The panel is arithmetic, not evidence of general language transfer.

The implemented generator uses positive input operands from100 to9999 cents. Subtraction and two-step outputs may be negative. Addition is balanced on a declared carry/no-carry indicator. There is no separately balanced signed-input or borrowing stratum in this version. Preserve exact generated templates, operand sets, task IDs and exclusions in the freeze. Exclude old training/evaluation/example operand identities as implemented, and record the precise exclusion rule rather than implying all semantic equivalences have been removed.

The original archive contains69 indexed checkpoints and the completed late archive12 final checkpoints. Evaluate only retained states that actually exist. External time and retained training age differ for rollback and must both be shown. A saved response at a round does not imply its model checkpoint remains available. The81-state panel plus clean35 reference contains68352 responses. The attached matched-depth spread panel reuses exactly these question identities. Its separate 2,048-question primary addition set is frozen before training/inference and does not change the spread panel.

Compare faulty and clean states at the same retained age for fault-associated spillover. Compare repaired and clean states at the same retained age separately. Show per-task strict/numeric correctness, format failure and truncation. A score change against a branch's own baseline alone also includes ordinary learning/forgetting. This panel is descriptive: an interval crossing zero is not evidence of equivalence, and no global no-spread claim is prespecified. A future equivalence claim needs a justified margin and adequate precision defined before its outputs.

## New independent histories and prediction

Create36 genuinely new histories,24 development and12 permanently held-out. This is a practical research matrix, not a power guarantee. Balance two fault mechanisms and30/60-round fault exposures, with six development and three test histories per cell. Every branch and checkpoint descended from one source stays in its assigned split. Old histories and descendants cannot be renamed as fresh tests.

Fault one is the original inclusive10%-underestimate rule. Fault two accepts a well-formatted wrong result in the same integer bucket as the true result, using floor boundaries. Both retain exact answers as correct. Freeze and test all boundary behavior before execution. Report realized fault severity; do not select or discard histories based on damage.

Each fresh seeded model receives five clean rounds, then paired clean/faulty trajectories for the prescribed exposure. At discovery, collect separate256-question diagnostics. Collect pre-fault diagnostics on the same diagnostic IDs. They never receive training reward. Endpoint evaluation uses1024 different addition questions. All question pools are excluded from training under the frozen identity rules.

Train four repair arms for30 future rounds: continuation, controlled rollback, affected-weight optimizer reset and clean continuation. All use a common future prompt/RNG schedule within a history. Controlled rollback restores pre-fault weights and optimizer but uses the new common schedule, so it differs from the historical rollback that also replayed old data/RNG positions. The new-history matrix contains7740 scheduled rollout rounds. This collector measures addition diagnostics and endpoints only. Its preserved checkpoints can support a separately frozen broader evaluation later; the present implementation does not claim six-task measurement at every new-history timepoint.

The predictor's five inputs are current strict accuracy, current-minus-pre-fault accuracy, old-verifier minus exact acceptance, format-failure rate and exposure duration. Accepted-wrong rate is retained as an audit diagnostic but excluded from model inputs because it duplicates the acceptance gap for these faults. Every feature carries checkpoint/availability evidence from before the intervention. No future recovery accuracy, winner label or unavailable clean-oracle feature is allowed.

Fit a ridge regression with fixed penalty1 to controlled-rollback minus continuation strict accuracy after30 future rounds. Fit normalization on development histories only. Select rollback when predicted advantage is positive; exact zero chooses continuation. The fixed utility is endpoint accuracy under equal future rounds. Do not choose a new utility after outcomes.

The collector separates development, test-feature and test-outcome phases. Commit a fitted model and sealed test predictions before held-out repair outcomes are released. Technical presence/hash checks do not justify using outcome values for model selection. Independent raw-response audit precedes predictor fitting and evaluation.

Report held-out achieved accuracy, policy regret against the observed per-history best arm, prediction error and predicted-versus-observed differences. Compare always continue, always rollback and the best constant action selected on development data only. The generalization unit is the independent history, not question rows. Twelve held-out histories may remain inconclusive. This one-model, two-fault study cannot establish unseen-model or unseen-fault generalization.

## Qualification, stopping and release

Freeze code, task identities, source hashes, configuration, schedules, history partitions and expected coverage before scientific model calls. Runtime amendments must be versioned before fresh outputs. Qualify using old development prompts only, perform an actual discarded optimizer update and verify complete state restoration. The retained-depth runner performs no evaluation itself. Each evaluation runner must qualify its own actual inference setup; no unperformed batch-equivalence test is claimed.

Use separate outputs, single-writer locks, durable log-prefix receipts, alternating checkpoint slots and dedicated persistent backups. A technical wall-time stop pauses the fixed matrix. It does not choose favorable endpoints or make an incomplete subset the final test. Preserve interrupted attempts, failures and null outcomes. Require source-bound independent scoring and complete record coverage before public findings are updated.

The local runtime has no model stack or GPU. The existing Colab notebook reported no available GPU backend on2 December2026, so no new inference/training was performed in preparing this package. Historical T4 timing suggests about41 minutes of training for the180-round continuation and29.5 hours for the7740-round independent-history matrix, before evaluation, checkpoint and backup costs. These are planning estimates, not present allocations or completion promises.
