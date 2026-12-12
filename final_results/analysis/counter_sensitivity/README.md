# Sensitivity of the 1.5B optimizer comparison

Run `python recheck.py` in Python 3 with assertions enabled. The script checks and uses `../figures_initial_state/inputs/paired_correct.csv`. It requires only the standard library.

An optional second check runs directly on the private experiment archive. Use `python recheck.py /path/to/completed_counter_records.zip` or supply the enclosing `RLVR_Completed_15B_Optimizer_Control_20261211.zip`. This mode checks the archive hash, recomputes 24,576 scores from text and operand sums in cents, and verifies the original baseline, window and final differences. Both modes produced byte-identical CSV files.

For each of 512 fixed addition questions, I compared full reset with counter reset after each of two prior training conditions. The interaction is the difference after faulty rewards minus the difference after clean rewards. All differences are in percentage points. Each question retains its paired outcomes across interventions, histories and rounds.

| Summary | Faulty | Clean | Interaction |
|---|---:|---:|---:|
| Original weighted mean | +1.324 | −0.065 | +1.389 |
| Equal weights on rounds 10, 20 and 30 | +1.497 | −0.065 | +1.563 |
| Omit one of three histories | +1.107 to +1.693 | −0.114 to −0.033 | +1.156 to +1.725 |
| Omit one of 512 questions | +1.239 to +1.424 | −0.109 to −0.011 | +1.305 to +1.489 |
| Positive / zero / negative question contributions | 46 / 457 / 9 | 7 / 497 / 8 | 47 / 453 / 12 |

In `summary.csv`, the numerator sums paired differences with integer weights 1, 2, 2 and 1 at rounds 0, 10, 20 and 30 for the original window. The denominator is the number of questions times the number of histories times the sum of weights. At a single round the numerator gives the net correct count across histories. The question signs describe net contributions, so a zero may include offsetting outcomes. In `drop_question.csv`, each omitted question has its own exact remaining estimate in percentage points.

The deletion ranges are descriptive checks performed after the original analysis. They do not quantify sampling uncertainty or establish replication on new training histories.
