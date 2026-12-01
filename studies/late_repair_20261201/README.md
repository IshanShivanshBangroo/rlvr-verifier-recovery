# Late verifier correction follow-up

This separate follow-up was frozen on 1 December 2026 before new held-out model responses. The completed original study remains unchanged. The full preparation archive, question file, exclusion inventory, source bundle, exact configuration and original-checkpoint hashes are retained in the existing private project Drive folder. `PRELAUNCH_REFERENCE.json` records their observed cryptographic identities.

The study compares permanent correction with continuation against complete restoration of the last-clean state, after 65 rounds of the original trajectories. It includes clean and never-corrected controls, all three existing seeds, 30 additional rounds per branch and 4,096 fresh arithmetic questions. This is a conditional follow-up selected after observing the original results, not new-seed replication.

Read `protocol.md` for the fixed endpoints and interpretation. Neither the existence of this protocol nor successful software tests establishes a recovery finding. Results are pending until all twelve branches, independent response audit and frozen analysis complete.

Validation before launch

- 25 unit tests passed.
- Batch 16 and batch 64 produced identical token sequences, text and truncation flags on 64 old questions at all six checked source checkpoints.
- The execution runner additionally verifies the frozen runtime and an old-question batch compatibility check before generating new held-out answers.
- Original model source and checkpoint bytes were verified against the retained raw archive.

After the run, execute the frozen `audit_late_repair.py --run RUN --source-run ORIGINAL_RUN --out AUDIT_JSON` before `analyze_late_repair.py --run RUN --out ANALYSIS_DIR`. Both reject inconsistent or incomplete evidence.
