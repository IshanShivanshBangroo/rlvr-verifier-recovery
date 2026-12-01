# Video narration

Target approximately seven minutes, within five to eight minutes. The twelve sections match the main slides in `SUBMISSION_CONTENT.md`. Speak only the paragraphs below each slide heading. Pause briefly on the primary interval and trajectory figures.

## Slide 1 · After the verifier is corrected

This project asks what should happen after a training verifier has rewarded wrong answers. Should training continue from the affected state, or should we restore the last clean state? I compare those choices using arithmetic, where an independent program can check every answer exactly. The original comparison was unresolved. A separate late-correction follow-up shows why final accuracy and the path of repair need separate measures.

## Slide 2 · The practical question is narrower than the known failure

Earlier work already shows that systematic verifier errors can disrupt learning. It also studies corrective feedback and repair after corrupted training. My contribution is a narrower comparison of permanent correction with continuation against complete historical-state rollback. I separate endpoint performance, prior competence and the initial condition required for a recovery claim. This is an empirical study of existing methods, rather than a new optimizer.

## Slide 3 · A wrong numerical answer can receive reward

Consider forty plus sixty. The answer is one hundred, but our faulty checker also accepts ninety-five because it rewards wrong underestimates within ten percent. In this constructed eight-response group, two answers are correct and six are wrong underestimates between ninety and ninety-seven. Exact checking gives different rewards. Faulty checking gives all eight responses one. Their standardized advantages become zero. So false credit can erase a useful comparison, even though the training reward looks better.

## Slide 4 · Five branches separate the training choices

Each seed starts with five clean rounds. The clean branch keeps exact verification. Three branches share thirty rounds of faulty training. At round thirty-five, one retains the fault, one corrects the verifier and continues, and one restores the complete round-five state before clean training. A random-error control provides a separate comparison. Every branch reaches external round sixty-five. Rollback restores weights, optimizer, scheduler, random state and data position together. It is a comparison of complete strategies.

## Slide 5 · All fifteen branches completed

The heatmap shows all fifteen completed branches across three fresh seeds. Each cell uses the same two thousand forty-eight held-out addition questions. The model and training rule are fixed. Never-corrected accuracy is lower in each seed, while the corrected strategies finish close together. These endpoint levels provide context, but the paired difference is the primary result. Subtraction is evaluated separately as an adjacent task. No seed or branch was removed because its outcome was unfavorable.

## Slide 6 · No resolved rollback advantage at the fixed endpoint

Rollback averaged ninety-one point four five five percent, and continuation ninety-one point three zero nine percent. The difference is positive zero point one four six percentage points, with a ninety-five percent interval from negative zero point four five six to positive zero point seven four nine. One seed favors continuation and two favor rollback. The interval resamples question identities while preserving all three paired outcomes. It is conditional on these trained policies, not uncertainty across future seeds. The evidence establishes neither superiority nor equivalence.

## Slide 7 · Continued fault exposure produced a later deficit

The complete trajectories show a separate finding. At round sixty-five, never-corrected accuracy averaged eighty-one point five nine two percent, against ninety point nine eight three percent for clean training. The exploratory deficit is nine point three nine one percentage points. Small earlier gaps therefore coexisted with larger later deterioration. This does not replace the primary comparison. The dotted jump at round thirty-five marks rollback restoration at the same time, without intervening training. It is not gradual recovery.

## Slide 8 · The recovery condition was not met

Our recovery definition required a clean-control deficit above five points in every seed before repair. At round thirty-five, the gaps were about two point two, one point two and one point seven points. None passed, so recovery time was not assessed. This is a scientific outcome of the completed protocol. Also, falling behind a clean control is different from losing prior competence. One faulty policy improved from its pre-fault score, and another kept the same total correct.

## Slide 9 · False credit changes the learning signal

The saved training responses help explain why reward alone is insufficient. In each seed, later faulty training produced fewer exactly correct sampled answers but more awarded credit. False rewards rose from roughly eighty to one hundred per early window to more than two hundred per later window. More informative groups lost their reward variation, and fewer optimizer updates occurred. These are training-sample diagnostics, not held-out accuracies or proof of one causal mechanism. The random control also had unequal exposure across policies.

## Slide 10 · Zero false credit can have different explanations

A separate inference study checked sixteen implementations on eighty common questions each, without training them. Zero false credit could mean all answers were correct. It could also reflect wrong outputs failing the required format or reaching the output cap. A post-hoc check relaxed only the final-answer marker. Incorrect awards increased from eighteen to fifty-four on the same saved outputs. This is a measurement result, not evidence that those implementations learned a fault or recovered from one.

## Slide 11 · Late correction favors continuation at the endpoint

The late-correction follow-up is now complete. It uses the same three source histories, four branches and fresh questions, with a protocol frozen before new answers. All three fresh clean-control gaps exceed five points. After thirty further rounds, rollback minus continuation is negative one point six two eight percentage points. The conditional question interval runs from negative two point two four six to negative one point zero two five. Every seed favors continuation at this endpoint. The conservative sensitivity interval includes zero. Rollback nevertheless has the smaller time-averaged deficit. These are different outcomes, not contradictory conclusions.

## Slide 12 · What the two studies establish

The original result and its failed recovery gate remain unchanged. In the later study, rollback qualifies immediately after restoration and confirms the three-check rule at round twenty in every seed. Continuation confirms at thirty in one seed; two remain censored within this budget, despite high final accuracy. Thus restoration reduces the early deficit, while continuation finishes higher. This compares whole strategies, not an isolated optimizer mechanism. One model and three selected histories cannot support a general rollback recommendation. Exact scores, reward exposure, eligibility and actual costs must remain distinct.
