# Late-verifier-correction follow-up

Status as of 1 December 2026, 10:38 Eastern. The experiment is running; its final results and revised paper are not yet complete. The first clean branch has executed all thirty new rounds and its scheduled endpoint evaluation. Later branches remain pending. Interim results do not change the frozen design.

## Scientific purpose

The completed original study found an exploratory 9.391-percentage-point deficit after uninterrupted faulty training. Its earlier intervention at round 35 did not meet the discovery-deficit gate, and its fixed rollback-minus-continuation endpoint was 0.146 points with a conditional 95% interval of [-0.456, 0.749]. Recovery time remains not assessed for that study.

The separate follow-up tests permanent correction with continuation against full last-clean-state restoration after the longer fault exposure. It includes clean and never-corrected controls, all three existing training histories, 30 new rounds per branch, and 4,096 fresh questions excluding 6,703 previously recorded operand pairs. This is a conditional follow-up chosen after original results, not new-seed replication. The protocol retains every seed and outcome. No favorable result is guaranteed or required.

The protocol and code were committed before new responses as `140fe209a2fe4c01e720cf929d9f1719bc8dbd39`. The full question set and frozen preparation were subsequently retained under `studies/late_repair_20261201/prepared/`; their exact hashes were already bound by the original commit. All 25 prelaunch tests passed. The live runner verified the recorded runtime and batch compatibility before fresh generation.

## Execution and evidence

- Notebook https://colab.research.google.com/drive/18JSgYRQAk-UQUonPLLfn4fgt440Pejb3
- Private evidence folder https://drive.google.com/drive/u/0/folders/1jbC3lrMZzvZF3T39SUydjO0MLh7MXJhy
- Started 2026-12-01T15:24:57.713672Z on Tesla T4 using the existing purchased balance.
- Current run `/content/rlvr-late-repair-run` and log `/content/late_repair_pipeline.log`.
- Frozen preparation `/content/rlvr-late-repair-prepared`.
- Driver `/content/late_repair_pipeline.py` runs training, independent raw audit, fixed analysis and a hash-verified private archive export.
- Persistent checkpoint snapshots every five rounds are in the dedicated `backups/` folder. `LATEST.json` identifies the last committed snapshot.
- `late_repair_completion.json` records actual state. Only `completed_and_audited`, accompanied by the complete branch inventory, audit and analysis receipts, supports completion.

The fixed schedule is twelve branch trajectories, 360 rollout rounds, 147,456 evaluation responses and 23,040 training responses. These remain expected totals until verified complete. The original completed study is never resumed or modified.

## Finalization

After all branches complete, verify the frozen input identities, full response coverage, independent scoring, shared faulty baselines, primary paired-question analysis and archive readback. Use the separate `reporting/render_followup.py` for figures and a concise numerical report. It requires completed analysis and a passed independent audit; it does not make model calls or recompute statistical choices.

Integrate the actual result into a dated revision of the existing paper and presentation. Preserve the original report. The primary endpoint remains distinct from the prespecified trajectory and cost summaries. A zero-crossing interval does not establish equivalence. Conditional intervals do not estimate new training-seed variability, and equal training rounds do not mean equal computation. Full-state rollback evaluates a whole recovery strategy rather than isolating optimizer state.

The course's research track asks for a meaningful advance in understanding, clear comparison with prior work, suitable baselines and metrics, and accurate individual contributions. The follow-up directly strengthens the recovery comparison. No private professor-specific feedback quotation has been verified, and neither a grade nor publication acceptance is assured.

Completion checks are scheduled hourly from 11:30 through 16:30 Eastern on 1 December. They continue auditing and report integration after the running experiment finishes. The final check must explicitly report unresolved work rather than silently marking it complete. Main remains unchanged; commits use the authorized review branches with checked head leases.
